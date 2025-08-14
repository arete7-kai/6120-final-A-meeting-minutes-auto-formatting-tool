# prepare_meeting_summ_data.py (stable)
import json, argparse, statistics, random, re
from pathlib import Path

# Regular expression to match and remove QMSum prompt prefixes like "Summarize ..."
QMSUM_PREFIX_RE = re.compile(r"^(summarize .*?\.\s*)", re.IGNORECASE | re.DOTALL)

def clean_text(s: str) -> str:
    """
    Clean text by:
    - Replacing invisible spaces and non-breaking spaces with normal spaces
    - Collapsing multiple spaces into one
    - Stripping leading/trailing spaces
    """
    s = s.replace("\u200b", " ").replace("\xa0", " ").replace("\u202f", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s

def strip_qmsum_prompt(s: str) -> str:
    """
    Remove QMSum prompt instructions like "Summarize the ..." from the beginning,
    keeping only the actual conversation text.
    """
    return QMSUM_PREFIX_RE.sub("", s).strip()

def detect_fields(dataset, candidate_pairs):
    """
    Try to automatically detect which fields in the dataset correspond to the source (dialogue) and target (summary).
    Priority:
    1. Check known candidate key name pairs (case-insensitive match)
    2. If not found, detect by average string length — assuming longer text is source, shorter is target
    """
    def lower_keys(d): 
        # Map lowercase key names to original key names
        return {k.lower(): k for k in d.keys()}
    
    def pick_by_candidates(keys_map):
        # Check if both source and target candidate keys exist in dataset
        for s, t in candidate_pairs:
            if s.lower() in keys_map and t.lower() in keys_map:
                return keys_map[s.lower()], keys_map[t.lower()]
        return None
    
    def auto_detect_fields(dset, max_probe=300):
        # Inspect up to `max_probe` examples to guess source/target fields by average length
        lens = {}
        n = 0
        for ex in dset:
            n += 1
            for k, v in ex.items():
                if isinstance(v, str):
                    lens.setdefault(k, []).append(len(v.strip()))
            if n >= max_probe:
                break
        stats = [(k, statistics.mean(v)) for k, v in lens.items() if len(v) >= 5]
        if not stats:
            return None
        stats.sort(key=lambda x: x[1], reverse=True)
        if len(stats) >= 2:
            return stats[0][0], stats[1][0]
        return None

    try:
        sample = next(iter(dataset))
    except StopIteration:
        return None
    keys_map = lower_keys(sample)
    return pick_by_candidates(keys_map) or auto_detect_fields(dataset)

def load_one_hf(name: str, split_names, min_src, min_tgt, max_src, max_tgt, strip_qmsum=False):
    """
    Load a single Hugging Face dataset by name.
    - Detect source and target fields
    - Clean and filter examples based on min/max length constraints
    - Optionally strip QMSum prompt from inputs
    """
    from datasets import load_dataset
    print(f"[load] {name}")
    ds = load_dataset(name)
    splits = split_names or [k for k in ["train", "validation", "test"] if k in ds] or list(ds.keys())

    # Known source-target key pairs for summarization datasets
    candidate_pairs = [
        ("dialogue", "summary"), ("Dialog", "Summary"), ("Dialogue", "Summaries"),
        ("transcript", "summary"), ("document", "summary"), ("text", "summary"),
        ("article", "summary"), ("source", "target"), ("src", "tgt"),
        ("meeting", "summary"), ("meeting_transcripts", "summary"),
        ("conversation", "summary"), ("utterances", "summary"),
        ("input", "output"),  # QMSum-cleaned format
    ]

    out = []
    for sp in splits:
        dset = ds[sp]
        pair = detect_fields(dset, candidate_pairs)
        if not pair:
            print(f"[warn] {name}/{sp}: cannot detect fields, skip.")
            continue
        s_key, t_key = pair
        print(f"[map] {name}/{sp}: SRC='{s_key}', TGT='{t_key}'")
        keep = 0
        for ex in dset:
            s = clean_text(str(ex.get(s_key, "")))
            t = clean_text(str(ex.get(t_key, "")))
            if not s or not t:
                continue
            if strip_qmsum and name.startswith("pszemraj/qmsum-cleaned"):
                s = strip_qmsum_prompt(s)
            if len(s) < min_src or len(t) < min_tgt:
                continue
            if max_src and len(s) > max_src:
                continue
            if max_tgt and len(t) > max_tgt:
                continue
            out.append({"src": s, "tgt": t, "_ds": name})
            keep += 1
        print(f"[ok] kept {keep} from {name}/{sp}")
    return out

def dedup(items):
    """
    Deduplicate dataset items based on normalized source-target pairs.
    Normalization removes extra spaces and converts to lowercase.
    """
    def norm(x):
        return re.sub(r"\s+", " ", x.lower()).strip()
    seen = set()
    out = []
    for ex in items:
        key = (norm(ex["src"]), norm(ex["tgt"]))
        if key in seen:
            continue
        seen.add(key)
        out.append(ex)
    return out

def main(args):
    # Ensure the output data directory exists
    Path("./data").mkdir(parents=True, exist_ok=True)

    # List of stable datasets to pull from Hugging Face
    datasets_to_pull = [
        "TanveerAman/AMI-Corpus-Text-Summarization",   # Dialogue / Summaries
        "pszemraj/qmsum-cleaned",                      # input / output (with prompt prefix)
    ]

    all_items = []
    for ds_name in datasets_to_pull:
        try:
            all_items.extend(load_one_hf(
                ds_name, split_names=None,
                min_src=args.min_src, min_tgt=args.min_tgt,
                max_src=args.max_src, max_tgt=args.max_tgt,
                strip_qmsum=args.strip_qmsum_prompt
            ))
        except Exception as e:
            print(f"[skip] {ds_name}: {e}")

    print(f"[stat] raw merged = {len(all_items)}")
    all_items = dedup(all_items)
    print(f"[stat] after dedup = {len(all_items)}")

    # Shuffle dataset to mix sources
    random.seed(42)
    random.shuffle(all_items)

    # Save merged dataset
    merged_path = Path(args.out_jsonl)
    with merged_path.open("w", encoding="utf-8") as fw:
        for ex in all_items:
            fw.write(json.dumps({"src": ex["src"], "tgt": ex["tgt"]}, ensure_ascii=False) + "\n")
    print(f"[save] merged -> {merged_path.resolve()}")

    # Optionally split into training and validation sets
    if args.write_splits:
        n = len(all_items)
        # Ensure validation set has at least 200 samples or 10% of the dataset, whichever is larger
        k = max(200, int(n * 0.1))
        # Ensure at least one training sample remains
        k = min(k, max(1, n - 1))
        val = all_items[:k]
        train = all_items[k:]
        train_p = merged_path.with_name("meetings_train.jsonl")
        val_p = merged_path.with_name("meetings_val.jsonl")
        with train_p.open("w", encoding="utf-8") as fw:
            for ex in train:
                fw.write(json.dumps({"src": ex["src"], "tgt": ex["tgt"]}, ensure_ascii=False) + "\n")
        with val_p.open("w", encoding="utf-8") as fw:
            for ex in val:
                fw.write(json.dumps({"src": ex["src"], "tgt": ex["tgt"]}, ensure_ascii=False) + "\n")
        print(f"[save] train -> {train_p.resolve()} ({len(train)})")
        print(f"[save] val   -> {val_p.resolve()} ({len(val)})")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_jsonl", type=str, default="./data/meetings_pairs.jsonl")
    ap.add_argument("--write_splits", action="store_true", help="Whether to also create train/val split files")
    ap.add_argument("--strip_qmsum_prompt", action="store_true", help="Remove QMSum instruction prefixes from source text")
    # Default thresholds are lenient to keep more data initially
    ap.add_argument("--min_src", type=int, default=80, help="Minimum number of characters for source text")
    ap.add_argument("--min_tgt", type=int, default=12, help="Minimum number of characters for target text")
    ap.add_argument("--max_src", type=int, default=12000, help="Maximum number of characters for source text")
    ap.add_argument("--max_tgt", type=int, default=1600, help="Maximum number of characters for target text")
    args = ap.parse_args()
    main(args)
