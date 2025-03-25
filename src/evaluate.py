import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import numpy as np
from tensorflow.data import Dataset
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from config import IMAGE_SIZE, BATCH_SIZE, CLASS_NAMES, DATASET_PATH, MODEL_SAVE_PATH, VAL_DIR
from src.model import Model
from src.utils import load_validation_data
from tensorflow.keras import layers
from sklearn.metrics import classification_report, confusion_matrix
from keras._tf_keras.keras.metrics import BinaryAccuracy
from src.evaluator import evaluate_model, compute_confusion_matrix, plot_confusion_matrix, compute_classification_report
from src.trainer import main as train_main

def main():

    trainer = train_main()

    # get validation data
    validation_data = trainer.validation_data[:2]
    validation_data = Dataset.from_tensor_slices(validation_data)
    validation_data = validation_data.shuffle(buffer_size=100)
    validation_data = validation_data.batch(BATCH_SIZE)#.repeat()

    # 📊 Evaluate
    eval_results = evaluate_model(trainer.model, validation_data, CLASS_NAMES)
    print("\n📊 Evaluation Results:\n", eval_results)

    # 🔍 Per-class analysis
    #y_true = trainer.validation_data[1]
    #y_pred = trainer.model.classify(trainer.validation_data[0])
    #y_pred = np.argmax(y_pred_probs, axis=1)

    print("\n📊 Classification Report:")
    classification_report(y_true, y_pred, target_names=CLASS_NAMES)

    print("🧩 Confusion Matrix:")
    plot_confusion_matrix(compute_confusion_matrix(y_true, y_pred), CLASS_NAMES)


if __name__ == "__main__":
    main()
 
