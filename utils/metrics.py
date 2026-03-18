from sklearn.metrics import roc_curve, precision_score,recall_score,f1_score,roc_auc_score

def classificationMetrics(y_true,y_pred):
    precision =precision_score(y_true,y_pred)
    recall = recall_score(y_true,y_pred)
    f1 = f1_score(y_true,y_pred)
    return precision,recall,f1

def roc_metrics(y_true, y_pred_prob):
    fpr, tpr, thresholds = roc_curve(y_true, y_pred_prob)
    auc_score = roc_auc_score(y_true, y_pred_prob)
    return fpr, tpr, auc_score