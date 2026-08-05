"""Linear entropy-mapped MiniLLM distillation."""

from .full_vocab import LinearLambdaFullVocabMiniLLMTrainer
from .topk import LinearLambdaTopKMiniLLMTrainer

__all__ = ["LinearLambdaFullVocabMiniLLMTrainer", "LinearLambdaTopKMiniLLMTrainer"]
