import csv
import json
from pathlib import Path

import modal

# MODEL_ID = "TheDrummer/Cydonia-24B-v2"# Any 24B uncensored/abliterated HF checkpoint
MODEL_ID = "TheDrummer/ministrations-8b-v1a"


image = modal.Image.debian_slim(python_version="3.11").pip_install("vllm>=0.6.4", "huggingface_hub[hf_transfer]").env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})

hf_cache = modal.Volume.from_name("hf-novel-cache", create_if_missing=True)
output_vol = modal.Volume.from_name("novel-outputs", create_if_missing=True)

app = modal.App("novel-6stage-pipeline", image=image)


@app.cls(
    gpu="L40S",  # 48GB VRAM: fits 24B in BF16/FP16 with 32K context window
    timeout=1800,  # 4-hour ceiling for large full-novel runs
    scaledown_window=30,
    volumes={
        "/root/.cache/huggingface": hf_cache,
        "/outputs": output_vol,
    },
)
class NovelPipeline:
    @modal.enter()
    def load_model(self) -> None:
        from vllm import LLM

        self.llm = LLM(
            model=MODEL_ID,
            max_model_len=32768,
            gpu_memory_utilization=0.92,
            enforce_eager=True,
        )
        self.tokenizer = self.llm.get_tokenizer()

    def _format_chat(self, system: str, user: str) -> str:
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def _run_batch(self, prompts: list[str], creative: bool = True, max_tokens: int = 4096) -> list[str]:
        from vllm import SamplingParams

        params = SamplingParams(
            temperature=0.85 if creative else 0.35,
            top_p=0.95 if creative else 0.90,
            min_p=0.05 if creative else 0.02,
            repetition_penalty=1.08 if creative else 1.03,
            max_tokens=max_tokens,
        )
        outputs = self.llm.generate(prompts, params)
        return [o.outputs.text.strip() for o in outputs]

    def _save_stage(self, run_dir: Path, stage_name: str, chapters: list[dict]) -> None:
        stage_dir = run_dir / stage_name
        stage_dir.mkdir(parents=True, exist_ok=True)
        for ch in chapters:
            fname = stage_dir / f"chapter_{int(ch['chapter']):02d}.md"
            fname.write_text(f"# Chapter {ch['chapter']}: {ch['title']}\n\n{ch['text']}", encoding="utf-8")
        output_vol.commit()

    @modal.method()
    def run_pipeline(
        self,
        book_title: str,
        outline_rows: list[dict],
        story_bible: str,
        custom_critique_prompt: str = "",
    ) -> dict:
        run_dir = Path("/outputs") / book_title.replace(" ", "_").lower()
        run_dir.mkdir(parents=True, exist_ok=True)

        system_writer = (
            "You are an uncensored adult fiction novelist. Write vivid, immersive, "
            "unfiltered prose with deep character interiority, natural dialogue, and "
            "explicit sensory detail. Never summarize or skip scenes; write every beat in full."
        )
        system_editor = (
            "You are a developmental and continuity editor for uncensored adult fiction. "
            "Be concrete, surgical, and objective. Never sanitize or censor explicit scenes."
        )

        # =====================================================================
        # STAGE 1: PARALLEL DRAFTS FROM BEATS
        # =====================================================================
        print("[Stage 1/6] Generating parallel initial drafts...")
        draft_prompts = []
        for row in outline_rows:
            user_msg = (
                f"Book Title: {book_title}\n"
                f"Story Bible & Context:\n{story_bible}\n\n"
                f"Chapter {row['chapter']}: {row['title']}\n"
                f"POV: {row.get('pov', '3rd person limited')}\n"
                f"Scene Beats:\n{row['beats']}\n\n"
                "Write the complete chapter in full prose:"
            )
            draft_prompts.append(self._format_chat(system_writer, user_msg))

        draft_texts = self._run_batch(draft_prompts, creative=True, max_tokens=4500)
        chapters = [{**row, "text": txt} for row, txt in zip(outline_rows, draft_texts)]
        self._save_stage(run_dir, "01_initial_drafts", chapters)

        # =====================================================================
        # STAGE 2: SEQUENTIAL COHERENCE CHECK (ROLLING CONTINUITY STATE)
        # =====================================================================
        print("[Stage 2/6] Running sequential coherence pass...")
        rolling_state = "Start of novel. No prior chapters."
        coherence_notes = []

        for ch in chapters:
            user_msg = (
                f"Story Bible:\n{story_bible}\n\n"
                f"Cumulative Continuity State Prior to This Chapter:\n{rolling_state}\n\n"
                f"Chapter {ch['chapter']} ({ch['title']}) Outline Beats:\n{ch['beats']}\n\n"
                f"Chapter {ch['chapter']} Draft:\n{ch['text']}\n\n"
                "Task:\n"
                "1. Identify any continuity errors against prior chapters or the story bible "
                "(timeline, physical positions, clothing/items, injuries, character knowledge, POV slips).\n"
                "2. Provide specific, actionable edit instructions for this chapter.\n"
                "3. Output an updated Cumulative Continuity State summarizing events, character states, "
                "and timeline after this chapter.\n\n"
                "Format strictly with two headers:\n"
                "### EDIT_INSTRUCTIONS\n(bullet points)\n"
                "### UPDATED_STATE\n(concise state summary)"
            )
            res = self._run_batch([self._format_chat(system_editor, user_msg)], creative=False, max_tokens=1500)
            if "### UPDATED_STATE" in res:
                parts = res.split("### UPDATED_STATE", 1)
                edits = parts.replace("### EDIT_INSTRUCTIONS", "").strip()
                rolling_state = parts.strip()
            else:
                edits = res
                rolling_state += f"\n- Ch {ch['chapter']}: {ch['title']} completed."
            coherence_notes.append(edits)

        # =====================================================================
        # STAGE 3: PARALLEL COHERENCE EDITS
        # =====================================================================
        print("[Stage 3/6] Applying parallel coherence edits...")
        coh_edit_prompts = []
        for ch, notes in zip(chapters, coherence_notes):
            user_msg = (
                f"Story Bible:\n{story_bible}\n\n"
                f"Original Chapter {ch['chapter']}: {ch['title']}\n{ch['text']}\n\n"
                f"Continuity & Coherence Edit Instructions:\n{notes}\n\n"
                "Rewrite the full chapter incorporating all continuity fixes while preserving "
                "voice, length, and explicit detail. Output only the revised chapter text:"
            )
            coh_edit_prompts.append(self._format_chat(system_writer, user_msg))

        coh_revised = self._run_batch(coh_edit_prompts, creative=True, max_tokens=4800)
        for ch, txt in zip(chapters, coh_revised):
            ch["text"] = txt
        self._save_stage(run_dir, "03_coherence_edited", chapters)

        # =====================================================================
        # STAGE 4: SEQUENTIAL CRITIQUE PASS
        # =====================================================================
        print("[Stage 4/6] Running sequential critique pass...")
        critique_rubric = custom_critique_prompt or (
            "Evaluate pacing, dialogue subtext, character motivation, sensory immersion, "
            "emotional/erotic tension buildup, and repetition across consecutive chapters."
        )
        prior_arc_notes = "Opening chapter."
        critique_notes = []

        for ch in chapters:
            user_msg = (
                f"Story Bible:\n{story_bible}\n\n"
                f"Critique Rubric:\n{critique_rubric}\n\n"
                f"Progression So Far:\n{prior_arc_notes}\n\n"
                f"Chapter {ch['chapter']}: {ch['title']}\n{ch['text']}\n\n"
                "Provide concrete rewrite instructions to elevate prose quality, pacing, and character dynamics, "
                "followed by a 2-sentence summary of how this chapter shifts the arc.\n\n"
                "Format strictly with two headers:\n"
                "### CRITIQUE_EDITS\n(actionable rewrite notes)\n"
                "### ARC_SHIFT\n(2-sentence summary)"
            )
            res = self._run_batch([self._format_chat(system_editor, user_msg)], creative=False, max_tokens=1500)
            if "### ARC_SHIFT" in res:
                parts = res.split("### ARC_SHIFT", 1)
                c_edits = parts.replace("### CRITIQUE_EDITS", "").strip()
                prior_arc_notes += f"\n- Ch {ch['chapter']}: {parts.strip()}"
            else:
                c_edits = res
            critique_notes.append(c_edits)

        # =====================================================================
        # STAGE 5: PARALLEL CRITIQUE EDITS
        # =====================================================================
        print("[Stage 5/6] Applying parallel critique edits...")
        crit_edit_prompts = []
        for ch, c_notes in zip(chapters, critique_notes):
            user_msg = (
                f"Story Bible:\n{story_bible}\n\n"
                f"Current Chapter {ch['chapter']}: {ch['title']}\n{ch['text']}\n\n"
                f"Editorial Critique & Rewrite Notes:\n{c_notes}\n\n"
                "Revise and elevate the full chapter based on these critique notes without cutting "
                "explicit scenes or rushing pacing. Output only the polished chapter text:"
            )
            crit_edit_prompts.append(self._format_chat(system_writer, user_msg))

        final_texts = self._run_batch(crit_edit_prompts, creative=True, max_tokens=4800)
        for ch, txt in zip(chapters, final_texts):
            ch["text"] = txt
        self._save_stage(run_dir, "05_final_manuscript", chapters)

        # =====================================================================
        # STAGE 6: SEQUENTIAL QUALITY CHECK (COMMENTS ONLY)
        # =====================================================================
        print("[Stage 6/6] Running final sequential QC (comments only)...")
        qc_memory = "Start of manuscript."
        qc_sections = []

        for ch in chapters:
            user_msg = (
                f"Story Bible:\n{story_bible}\n\n"
                f"Previous Chapters QC Log:\n{qc_memory}\n\n"
                f"Final Chapter {ch['chapter']}: {ch['title']}\n{ch['text']}\n\n"
                "Perform a final editorial quality check. DO NOT rewrite the chapter. Output ONLY:\n"
                "- **Coherence & Continuity Status:** (Pass / Minor Flag + details)\n"
                "- **Prose, Pacing & Tone Notes:** (strengths and remaining rough edges)\n"
                "- **Remaining Line-Edit Suggestions:** (specific phrases or beats worth a manual look)"
            )
            qc_out = self._run_batch([self._format_chat(system_editor, user_msg)], creative=False, max_tokens=1000)
            qc_sections.append(f"## Chapter {ch['chapter']}: {ch['title']}\n\n{qc_out}")
            qc_memory += f"\nCh {ch['chapter']} checked."

        qc_report = f"# Final Editorial Quality Report: {book_title}\n\n" + "\n\n---\n\n".join(qc_sections)
        (run_dir / "06_final_qc_comments.md").write_text(qc_report, encoding="utf-8")
        output_vol.commit()

        return {
            "book_title": book_title,
            "chapters": chapters,
            "qc_report": qc_report,
        }


@app.local_entrypoint()
def main(
    title: str = "My Novel",
    input_dir: str = "./project_input",
    output_dir: str = "./project_output",
) -> None:
    in_path = Path(input_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Load Markdown story bible (supports single file or concatenating all .md files except critique_prompt.md)
    bible_parts = []
    for md_file in sorted(in_path.glob("*.md")):
        if md_file.name != "critique_prompt.md":
            bible_parts.append(f"## Source: {md_file.name}\n{md_file.read_text(encoding='utf-8')}")
    story_bible = "\n\n".join(bible_parts)

    critique_file = in_path / "critique_prompt.md"
    custom_critique = critique_file.read_text(encoding="utf-8") if critique_file.exists() else ""

    with (in_path / "outline.csv").open("r", encoding="utf-8-sig") as f:
        outline_rows = list(csv.DictReader(f))

    pipeline = NovelPipeline()
    result = pipeline.run_pipeline.remote(
        book_title=title,
        outline_rows=outline_rows,
        story_bible=story_bible,
        custom_critique_prompt=custom_critique,
    )

    # Save final chapters + QC report locally
    for ch in result["chapters"]:
        ch_file = out_path / f"chapter_{int(ch['chapter']):02d}.md"
        ch_file.write_text(f"# Chapter {ch['chapter']}: {ch['title']}\n\n{ch['text']}", encoding="utf-8")

    (out_path / "06_final_qc_comments.md").write_text(result["qc_report"], encoding="utf-8")
    (out_path / "full_run_backup.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Pipeline complete. Files saved to {out_path.resolve()}")
