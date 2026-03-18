import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from src.trainer import trainer
from utils.metrics import classificationMetrics, roc_metrics

def evaluator(history,model,X_test,y_test):
    # loss curve
    plt.plot(history.history['loss'])
    plt.plot(history.history['val_loss'])
    plt.title("Loss Curve")
    plt.show()

    # accuracy curve
    plt.plot(history.history['accuracy'])
    plt.plot(history.history['val_accuracy'])
    plt.title("Accuracy Curve")
    plt.show()

    # confusion matrix
    y_pred_prob = model.predict(X_test).ravel() 
    print("\nFraud Risk Scores:")
    for i, risk in enumerate(y_pred_prob[:10]):  
        print(f"\nTransaction {i+1}")
        print(f"Risk Score: {risk:.4f}")

        if risk > 0.5:
            print("Fraud Detected")
        else:
            print("Transaction Normal")

    y_predict = (y_pred_prob > 0.5).astype(int)
    cm = confusion_matrix(y_test,y_predict)
    print(f"Confusion Matrix : \n{cm}")

    precision, recall, f1 = classificationMetrics(y_test,y_predict)
    print(f"Precision: {precision}")
    print(f"Recall: {recall}")
    print(f"F1 Score: {f1}")

    # roc metrics
    fpr, tpr, auc_score = roc_metrics(y_test,y_pred_prob)
    plt.title("ROC Curve")
    plt.plot(fpr, tpr, label = f"AUC = {auc_score:.4f}")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend() 
    plt.show()