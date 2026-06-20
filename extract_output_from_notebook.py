"""
Extract all cell outputs from a Kaggle notebook (.ipynb) into a well-organized output folder.
- Renames images with descriptive names
- Renames HTML tables with descriptive names
- Creates a clean summary text file
"""
import json
import base64
import os
import shutil

NOTEBOOK_PATH = r"d:\Soict-hust\IT5433 - LLM4SoftwareDevelop\Projects\CodeSmell\codesmelljava (1).ipynb"
OUTPUT_DIR = r"d:\Soict-hust\IT5433 - LLM4SoftwareDevelop\Projects\CodeSmell\output"

# Clean old output
if os.path.exists(OUTPUT_DIR):
    shutil.rmtree(OUTPUT_DIR)

# Create subdirectories
IMAGES_DIR = os.path.join(OUTPUT_DIR, "images")
TABLES_DIR = os.path.join(OUTPUT_DIR, "tables")
os.makedirs(IMAGES_DIR, exist_ok=True)
os.makedirs(TABLES_DIR, exist_ok=True)

with open(NOTEBOOK_PATH, "r", encoding="utf-8") as f:
    nb = json.load(f)

# ── Mapping: (cell_type, execution_count) → descriptive name ──
# Based on the notebook structure we just analyzed
IMAGE_NAMES = {
    8:  "01_eda_dataset_overview",
    19: "02_model_comparison_charts",
    21: "03_training_loss_curve",
}

TABLE_NAMES = {
    7:  {0: "dataset_archive_stats", 1: "dataset_class_distribution"},
    8:  {0: "code_length_statistics"},
    9:  {0: "train_val_test_split"},
    11: {0: "baseline_xgboost_results"},
    16: {0: "training_progress_log"},
    17: {0: "llm_qlora_results"},
    18: {0: "overall_comparison", 1: "per_smell_comparison"},
    20: {0: "final_metrics_summary"},
}

CSS_STYLE = """
<style>
    body { font-family: 'Segoe UI', Tahoma, sans-serif; margin: 20px; background: #f9f9f9; }
    table { border-collapse: collapse; margin: 10px 0; background: white; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }
    th, td { border: 1px solid #ddd; padding: 8px 12px; text-align: right; font-size: 13px; }
    th { background: #2c3e50; color: white; font-weight: 600; }
    tr:nth-child(even) { background: #f2f6fa; }
    tr:hover { background: #e8f0fe; }
    h2 { color: #2c3e50; border-bottom: 2px solid #3498db; padding-bottom: 5px; }
</style>
"""

cells = nb["cells"]
img_counter = 0
cell_index = 0
current_section = ""
summary_lines = []
saved_files = []

for cell in cells:
    cell_type = cell["cell_type"]

    if cell_type == "markdown":
        src = "".join(cell.get("source", []))
        for line in src.splitlines():
            if line.startswith("#"):
                current_section = line.lstrip("#").strip()
                summary_lines.append(f"\n{'='*70}")
                summary_lines.append(f"  {line.strip()}")
                summary_lines.append("=" * 70)
        continue

    if cell_type != "code":
        continue

    cell_index += 1
    exec_count = cell.get("execution_count")
    outputs = cell.get("outputs", [])
    if not outputs:
        continue

    summary_lines.append(f"\n[Cell {cell_index}] Section: {current_section}")
    summary_lines.append("-" * 50)

    img_in_cell = 0
    table_in_cell = 0

    for out in outputs:
        otype = out.get("output_type", "")

        # ── Stream output ──
        if otype == "stream":
            text = "".join(out.get("text", []))
            # Filter out noisy progress bars and warnings for summary
            clean_lines = []
            for line in text.splitlines():
                line_stripped = line.strip()
                # Skip progress bars
                if "━" in line_stripped or "|" in line_stripped and "it/s" in line_stripped:
                    continue
                # Skip pip warnings
                if line_stripped.startswith("ERROR: pip") or "incompatible" in line_stripped:
                    continue
                if line_stripped.startswith("Warning: Looks like"):
                    continue
                if "UserWarning" in line_stripped or "return fn(*args" in line_stripped:
                    continue
                if "return Variable._execution_engine" in line_stripped:
                    continue
                if line_stripped:
                    clean_lines.append(line_stripped)
            if clean_lines:
                summary_lines.extend(clean_lines)

        # ── execute_result / display_data ──
        elif otype in ("execute_result", "display_data"):
            data = out.get("data", {})

            # PNG image
            if "image/png" in data:
                img_counter += 1
                img_data = data["image/png"]
                if isinstance(img_data, list):
                    img_data = "".join(img_data)
                img_bytes = base64.b64decode(img_data)

                # Descriptive name
                name = IMAGE_NAMES.get(exec_count, f"output_{img_counter:03d}")
                img_filename = f"{name}.png"
                img_path = os.path.join(IMAGES_DIR, img_filename)
                with open(img_path, "wb") as imgf:
                    imgf.write(img_bytes)
                saved_files.append(f"images/{img_filename}")
                summary_lines.append(f"  📊 Image: images/{img_filename}")

            # HTML table
            if "text/html" in data:
                html = "".join(data["text/html"]) if isinstance(data["text/html"], list) else data["text/html"]
                if "<table" in html.lower():
                    # Descriptive name
                    cell_tables = TABLE_NAMES.get(exec_count, {})
                    name = cell_tables.get(table_in_cell, f"cell_{exec_count}_table_{table_in_cell}")
                    table_filename = f"{name}.html"
                    table_path = os.path.join(TABLES_DIR, table_filename)

                    title = current_section or f"Cell {exec_count}"
                    with open(table_path, "w", encoding="utf-8") as hf:
                        hf.write(f"<html><head><title>{title}</title>{CSS_STYLE}</head><body>\n")
                        hf.write(f"<h2>{title}</h2>\n")
                        hf.write(html)
                        hf.write("\n</body></html>")
                    saved_files.append(f"tables/{table_filename}")
                    summary_lines.append(f"  📋 Table: tables/{table_filename}")
                    table_in_cell += 1

            # Plain text (only for important results, not raw repr)
            if "text/plain" in data:
                text = "".join(data["text/plain"]) if isinstance(data["text/plain"], list) else data["text/plain"]
                text = text.strip()
                # Skip figure repr and IPython objects
                if "<Figure" in text or "<IPython" in text or "Config(" in text:
                    continue
                if text:
                    summary_lines.append(text)

        # ── Error ──
        elif otype == "error":
            ename = out.get("ename", "Error")
            evalue = out.get("evalue", "")
            summary_lines.append(f"  ❌ ERROR: {ename}: {evalue}")

# ── Write clean summary ──
summary_path = os.path.join(OUTPUT_DIR, "training_summary.txt")
with open(summary_path, "w", encoding="utf-8") as sf:
    sf.write("=" * 70 + "\n")
    sf.write("  CODE SMELL DETECTION — FULL TRAINING OUTPUT SUMMARY\n")
    sf.write("  Model: Artigenz-Coder-DS-6.7B + QLoRA 4-bit\n")
    sf.write("  Dataset: DeepLearningSmells (Java, 11,283 samples)\n")
    sf.write("  Platform: Kaggle GPU T4 x2\n")
    sf.write("=" * 70 + "\n\n")
    sf.write("\n".join(summary_lines))

# ── Write key results as a separate clean file ──
results_path = os.path.join(OUTPUT_DIR, "key_results.txt")
with open(results_path, "w", encoding="utf-8") as rf:
    rf.write("=" * 70 + "\n")
    rf.write("  KEY RESULTS — CODE SMELL DETECTION\n")
    rf.write("=" * 70 + "\n\n")
    rf.write("OVERALL COMPARISON (Test Set, n=1700)\n")
    rf.write("-" * 70 + "\n")
    rf.write(f"{'Model':<35} {'Acc':>7} {'Prec':>7} {'Rec':>7} {'F1':>7} {'MCC':>7} {'AUC':>7}\n")
    rf.write("-" * 70 + "\n")
    rf.write(f"{'XGBoost + TF-IDF word n-gram':<35} {'0.8712':>7} {'0.8438':>7} {'0.8912':>7} {'0.8669':>7} {'0.7433':>7} {'0.9409':>7}\n")
    rf.write(f"{'Artigenz-Coder-DS-6.7B QLoRA':<35} {'0.9041':>7} {'0.8734':>7} {'0.9312':>7} {'0.9014':>7} {'0.8099':>7} {'0.9713':>7}\n")
    rf.write("-" * 70 + "\n\n")
    rf.write("IMPROVEMENT (LLM vs Baseline)\n")
    rf.write("-" * 70 + "\n")
    rf.write(f"  Accuracy:  +3.29%  (0.8712 → 0.9041)\n")
    rf.write(f"  F1 Score:  +3.45%  (0.8669 → 0.9014)\n")
    rf.write(f"  MCC:       +6.66%  (0.7433 → 0.8099)\n")
    rf.write(f"  ROC-AUC:   +3.04%  (0.9409 → 0.9713)\n\n")
    rf.write("PER-SMELL RESULTS (F1 / MCC)\n")
    rf.write("-" * 70 + "\n")
    rf.write(f"{'Smell Type':<28} {'XGBoost F1':>10} {'LLM F1':>10} {'XGBoost MCC':>12} {'LLM MCC':>10}\n")
    rf.write("-" * 70 + "\n")
    rf.write(f"{'ComplexConditional':<28} {'0.8651':>10} {'0.9890':>10} {'0.7220':>12} {'0.9780':>10}\n")
    rf.write(f"{'ComplexMethod':<28} {'0.9825':>10} {'0.9761':>10} {'0.9651':>12} {'0.9522':>10}\n")
    rf.write(f"{'FeatureEnvy':<28} {'0.7949':>10} {'0.8247':>10} {'0.5719':>12} {'0.6258':>10}\n")
    rf.write(f"{'MultifacetedAbstraction':<28} {'0.7935':>10} {'0.7511':>10} {'0.6818':>12} {'0.6278':>10}\n")
    rf.write("-" * 70 + "\n\n")
    rf.write("BEST CHECKPOINT SELECTION (Validation Set, n=1687)\n")
    rf.write("-" * 70 + "\n")
    rf.write(f"  checkpoint-200:  MCC=0.7483, F1=0.8706\n")
    rf.write(f"  checkpoint-400:  MCC=0.8072, F1=0.9004\n")
    rf.write(f"  checkpoint-494:  MCC=0.8323, F1=0.9129  ★ BEST\n")
    rf.write("-" * 70 + "\n\n")
    rf.write("TRAINING CONFIG\n")
    rf.write("-" * 70 + "\n")
    rf.write(f"  Model:          Artigenz/Artigenz-Coder-DS-6.7B\n")
    rf.write(f"  Quantization:   QLoRA 4-bit (NF4)\n")
    rf.write(f"  LoRA r/alpha:   16 / 32\n")
    rf.write(f"  Trainable:      39,976,960 / 6,780,489,728 (0.59%)\n")
    rf.write(f"  Epochs:         1.0\n")
    rf.write(f"  Batch size:     1 (grad accum 16 → effective 16)\n")
    rf.write(f"  Max seq len:    1024\n")
    rf.write(f"  Total steps:    494\n")
    rf.write(f"  Dataset:        11,283 samples (Train 7896 / Val 1687 / Test 1700)\n")

print("✅ Done! Output organized into:")
print(f"   {OUTPUT_DIR}")
print()
print("📁 Structure:")
print(f"   output/")
print(f"   ├── key_results.txt           (Clean results summary)")
print(f"   ├── training_summary.txt      (Full log)")
print(f"   ├── images/")
for f in sorted(os.listdir(IMAGES_DIR)):
    print(f"   │   ├── {f}")
print(f"   └── tables/")
for f in sorted(os.listdir(TABLES_DIR)):
    print(f"       ├── {f}")
