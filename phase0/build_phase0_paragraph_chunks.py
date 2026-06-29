import json
import os
import re


def split_paragraphs(text):
    
    parts = re.split(r"\n\s*\n", text)
    clean = []

    for p in parts:
        p = p.strip()
        if len(p) == 0:
            continue
        clean.append(p)

    return clean


def build_paragraph_chunks(input_path, output_path):

    with open(input_path, "r", encoding="utf-8") as f:
        section_chunks = json.load(f)

    paragraph_chunks = []

    pid = 1

    for sec in section_chunks:

        chapter = sec.get("chapter", "")
        section = sec.get("title", "")

        text = sec.get("text", "")

        paragraphs = split_paragraphs(text)

        for p in paragraphs:

            paragraph_chunks.append({
                "chunk_id": f"pchunk_{pid:06d}",
                "chapter": chapter,
                "section": section,
                "text": p
            })

            pid += 1

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(paragraph_chunks, f, ensure_ascii=False, indent=2)

    print(f"生成を完成した: {output_path}")
    print(f"chunkの数: {len(paragraph_chunks)}")


if __name__ == "__main__":

    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

    input_path = os.path.join(BASE_DIR, "phase0_chunks.json")
    output_path = os.path.join(BASE_DIR, "phase0_paragraph_chunks.json")

    build_paragraph_chunks(input_path, output_path)
