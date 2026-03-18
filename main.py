from src.trainer import trainer
from src.evaluator import evaluator

model, history, X_test, y_test = trainer()
evaluator(history, model, X_test, y_test)