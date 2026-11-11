#!/usr/bin/env python3
"""Pack Mem-Gallery raw data into standardized benchmark corpus and evaluation files.

Outputs in output_dir:
- corpus.jsonl: 4,965 total searchable memory units (3,962 text rounds + 1,003 stored images).
- heldout_single.jsonl: 579 clean single-target queries (len(clue) == 1).
- heldout_all.jsonl: 1,711 total queries (including multi-clue).
- images/: symlinked or copied scenario images.
"""

import argparse
import glob
import json
import os
import shutil
import sys
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Package Mem-Gallery for Pager Track 2")
    parser.add_argument(
        "--raw_dir",
        type=str,
        default="/Users/hamdi/Research/Other/COMP550/Mem-Gallery",
        help="Path to raw Mem-Gallery repository",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="lab/data/mem_gallery",
        help="Path to output packaged benchmark directory",
    )
    parser.add_argument(
        "--symlink_images",
        action="store_true",
        default=True,
        help="Symlink images rather than copying",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    raw_dir = Path(args.raw_dir)
    output_dir = Path(args.output_dir)
    dialog_dir = raw_dir / "data" / "dialog"
    image_dir = raw_dir / "data" / "image"

    if not dialog_dir.exists():
        print(f"Error: Dialog directory not found at {dialog_dir}", file=sys.stderr)
        sys.exit(1)

    output_dir.mkdir(parents=True, exist_ok=True)
    out_images_dir = output_dir / "images"
    out_images_dir.mkdir(parents=True, exist_ok=True)

    # Link/copy images scenario subdirectories
    for sc_path in sorted(image_dir.iterdir()):
        if sc_path.is_dir():
            target_sc_dir = out_images_dir / sc_path.name
            if not target_sc_dir.exists():
                if args.symlink_images:
                    try:
                        os.symlink(sc_path.resolve(), target_sc_dir)
                    except OSError:
                        shutil.copytree(sc_path, target_sc_dir)
                else:
                    shutil.copytree(sc_path, target_sc_dir)

    dialog_files = sorted(glob.glob(str(dialog_dir / "*.json")))
    print(f"Found {len(dialog_files)} scenario dialogue JSON files.")

    corpus_units = []
    heldout_single = []
    heldout_all = []

    total_text_rounds = 0
    total_stored_images = 0

    for df_path in dialog_files:
        scenario = Path(df_path).stem
        with open(df_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        multi_session_dialogues = data.get("multi_session_dialogues", [])
        qas = data.get("human-annotated QAs", [])

        # Map round -> list of image_ids in this scenario
        round_to_images = {}
        scenario_image_set = set()

        # Process dialogue rounds & stored images
        for session in multi_session_dialogues:
            session_id = session.get("session_id", "")
            session_date = session.get("date", "")
            dialogues = session.get("dialogues", [])

            for dlg in dialogues:
                round_id = dlg.get("round", "")
                user_utt = dlg.get("user", "")
                asst_utt = dlg.get("assistant", "")

                # Text memory unit
                global_text_id = f"{scenario}::{round_id}"
                corpus_units.append(
                    {
                        "unit_id": round_id,
                        "global_id": global_text_id,
                        "modality": "text",
                        "scenario": scenario,
                        "session_id": session_id,
                        "date": session_date,
                        "content": f"User: {user_utt}\nAssistant: {asst_utt}",
                    }
                )
                total_text_rounds += 1

                # Stored image memory units (if present in dialogue)
                image_ids = dlg.get("image_id", [])
                input_images = dlg.get("input_image", [])
                captions = dlg.get("image_caption", [])
                if image_ids:
                    round_to_images[round_id] = list(image_ids)
                    scenario_image_set.update(image_ids)

                for idx, img_id in enumerate(image_ids):
                    global_img_id = f"{scenario}::{img_id}"
                    img_rel = input_images[idx] if idx < len(input_images) else ""
                    # Normalize image path to images/<scenario>/<filename>
                    img_filename = os.path.basename(img_rel)
                    norm_img_path = f"images/{scenario}/{img_filename}"
                    caption = captions[idx] if idx < len(captions) else ""

                    corpus_units.append(
                        {
                            "unit_id": img_id,
                            "global_id": global_img_id,
                            "modality": "image",
                            "scenario": scenario,
                            "session_id": session_id,
                            "round": round_id,
                            "date": session_date,
                            "image_path": norm_img_path,
                            "caption": caption,
                        }
                    )
                    total_stored_images += 1

        # Process QAs
        for q_idx, q in enumerate(qas):
            point = q.get("point", "")
            question = q.get("question", "")
            answer = q.get("answer", "")
            clues = q.get("clue", [])
            session_ids = q.get("session_id", [])
            q_img_rel = q.get("question_image")
            norm_q_img = None
            if q_img_rel:
                norm_q_img = f"images/{scenario}/{os.path.basename(q_img_rel)}"

            # Determine primary target unit
            is_image_target = isinstance(answer, str) and (":IMG_" in answer)
            if is_image_target:
                # If answer contains multiple comma-separated image IDs or trailing punctuation, clean it
                clean_ans = answer.strip().rstrip(".")
                if clean_ans in scenario_image_set:
                    target_unit_id = clean_ans
                elif clues and clues[0] in round_to_images and round_to_images[clues[0]]:
                    # Correction for annotation typo (e.g. D5:IMG_006 -> D6:IMG_006)
                    target_unit_id = round_to_images[clues[0]][0]
                else:
                    target_unit_id = clean_ans.split(",")[0].strip()
                target_modality = "image"
            elif clues:
                target_unit_id = clues[0]
                target_modality = "text"
            else:
                target_unit_id = None
                target_modality = None

            query_record = {
                "query_id": f"{scenario}_q_{q_idx:04d}",
                "scenario": scenario,
                "point": point,
                "query_text": question,
                "query_image": norm_q_img,
                "answer": answer,
                "clue": clues,
                "session_id": session_ids,
                "target_unit_id": target_unit_id,
                "target_global_id": f"{scenario}::{target_unit_id}" if target_unit_id else None,
                "target_modality": target_modality,
            }

            heldout_all.append(query_record)

            if len(clues) == 1 and target_unit_id is not None:
                heldout_single.append(query_record)

    # Write files
    corpus_file = output_dir / "corpus.jsonl"
    with open(corpus_file, "w", encoding="utf-8") as f:
        for u in corpus_units:
            f.write(json.dumps(u, ensure_ascii=False) + "\n")

    single_file = output_dir / "heldout_single.jsonl"
    with open(single_file, "w", encoding="utf-8") as f:
        for q in heldout_single:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")

    all_file = output_dir / "heldout_all.jsonl"
    with open(all_file, "w", encoding="utf-8") as f:
        for q in heldout_all:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")

    print(f"Packaged Mem-Gallery Summary:")
    print(f"  Total text rounds: {total_text_rounds}")
    print(f"  Total stored images: {total_stored_images}")
    print(f"  Total corpus units: {len(corpus_units)} -> {corpus_file}")
    print(f"  Held-out single-target QAs: {len(heldout_single)} -> {single_file}")
    print(f"  Held-out all QAs: {len(heldout_all)} -> {all_file}")


if __name__ == "__main__":
    main()
