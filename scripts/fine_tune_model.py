"""
Fine-tune all-MiniLM-L6-v2 on travel Q&A pairs.
Run: python scripts/fine_tune_model.py
Time: ~30-60 minutes on CPU
"""
import sys
import os
import json
import random

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sentence_transformers import SentenceTransformer, InputExample, losses
from sentence_transformers.evaluation import InformationRetrievalEvaluator
from torch.utils.data import DataLoader

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
BASE_MODEL    = "all-MiniLM-L6-v2"
OUTPUT_MODEL  = "./saved_models/guidora-travel-transformer"
TRAINING_FILE = "./data/training_data.json"
NUM_EPOCHS    = 3
BATCH_SIZE    = 32
WARMUP_STEPS  = 100
MAX_PAIRS     = 20000  # use 20k pairs (enough, faster than all 74k)


def load_training_pairs(path: str, max_pairs: int) -> list:
    """Load and sample training pairs from JSON"""
    print(f"Loading training data from {path}...")
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    random.shuffle(data)
    data = data[:max_pairs]
    print(f"Using {len(data):,} pairs for training\n")
    return data


def build_train_examples(pairs: list) -> list:
    """Convert pairs to InputExample format for sentence-transformers"""
    examples = []
    for pair in pairs:
        query    = pair['query']
        positive = pair['positive']
        if query and positive:
            examples.append(InputExample(texts=[query, positive]))
    return examples


def build_evaluator(pairs: list, sample_size: int = 200):
    """
    Build an evaluator to measure retrieval accuracy.
    Tests: given a query, does the model retrieve the right venue?
    """
    sample = random.sample(pairs, min(sample_size, len(pairs)))

    queries    = {}
    corpus     = {}
    relevant   = {}

    for i, pair in enumerate(sample):
        q_id = f"q_{i}"
        c_id = f"c_{i}"
        queries[q_id]  = pair['query']
        corpus[c_id]   = pair['positive']
        relevant[q_id] = {c_id}

    return InformationRetrievalEvaluator(
        queries=queries,
        corpus=corpus,
        relevant_docs=relevant,
        name="travel-retrieval",
        show_progress_bar=False,
    )


def fine_tune():
    print("=" * 60)
    print("GUIDORA — Fine-tuning Sentence Transformer")
    print("=" * 60)
    print(f"Base model  : {BASE_MODEL}")
    print(f"Output path : {OUTPUT_MODEL}")
    print(f"Epochs      : {NUM_EPOCHS}")
    print(f"Batch size  : {BATCH_SIZE}")
    print(f"Max pairs   : {MAX_PAIRS:,}")
    print("=" * 60 + "\n")

    # ── Step 1: Load base model ──
    print("Step 1: Loading base model...")
    model = SentenceTransformer(BASE_MODEL)
    print(f"Model loaded: {BASE_MODEL}\n")

    # ── Step 2: Load training data ──
    print("Step 2: Loading training data...")
    pairs    = load_training_pairs(TRAINING_FILE, MAX_PAIRS)

    # Split: 90% train, 10% eval
    split        = int(len(pairs) * 0.9)
    train_pairs  = pairs[:split]
    eval_pairs   = pairs[split:]

    print(f"Train pairs : {len(train_pairs):,}")
    print(f"Eval pairs  : {len(eval_pairs):,}\n")

    # ── Step 3: Build DataLoader ──
    print("Step 3: Building training examples...")
    train_examples = build_train_examples(train_pairs)
    train_dataloader = DataLoader(
        train_examples,
        shuffle=True,
        batch_size=BATCH_SIZE
    )
    print(f"Training batches: {len(train_dataloader):,}\n")

    # ── Step 4: Define loss ──
    # MultipleNegativesRankingLoss:
    # For each (query, positive) pair in a batch,
    # all other positives act as negatives.
    # This is the best loss for retrieval fine-tuning.
    print("Step 4: Setting up loss function...")
    train_loss = losses.MultipleNegativesRankingLoss(model=model)
    print("Loss: MultipleNegativesRankingLoss\n")

    # ── Step 5: Build evaluator ──
    print("Step 5: Building evaluator...")
    evaluator = build_evaluator(eval_pairs)
    print("Evaluator ready\n")

    # ── Step 6: Evaluate BEFORE fine-tuning ──
    print("=" * 60)
    print("BASELINE (before fine-tuning):")
    print("=" * 60)
    baseline_score = evaluator(model, output_path=None)
    print(f"Baseline retrieval score: {baseline_score:.4f}\n")

    # ── Step 7: Fine-tune ──
    print("=" * 60)
    print("Starting fine-tuning...")
    print("=" * 60)

    os.makedirs(OUTPUT_MODEL, exist_ok=True)

    model.fit(
        train_objectives=[(train_dataloader, train_loss)],
        evaluator=evaluator,
        epochs=NUM_EPOCHS,
        warmup_steps=WARMUP_STEPS,
        output_path=OUTPUT_MODEL,
        show_progress_bar=True,
        save_best_model=True,
    )

    # ── Step 8: Evaluate AFTER fine-tuning ──
    print("\n" + "=" * 60)
    print("RESULTS (after fine-tuning):")
    print("=" * 60)
    final_model = SentenceTransformer(OUTPUT_MODEL)
    final_score = evaluator(final_model, output_path=None)

    print(f"Baseline score : {baseline_score:.4f}")
    print(f"Final score    : {final_score:.4f}")
    improvement = ((final_score - baseline_score) / baseline_score) * 100
    print(f"Improvement    : +{improvement:.1f}%")

    print("\n" + "=" * 60)
    print("Fine-tuning complete!")
    print(f"Model saved to: {OUTPUT_MODEL}")
    print("=" * 60)


if __name__ == "__main__":
    fine_tune()