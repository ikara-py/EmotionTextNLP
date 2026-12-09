from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

def metrics(val, pred, average='weighted'):
    accuracy = accuracy_score(val, pred)
    precision = precision_score(val, pred, average=average)
    recall = recall_score(val, pred, average=average)
    f1 = f1_score(val, pred, average=average)

    return accuracy, precision, recall, f1


def get_classification_report(y_true, y_pred, target_names, digits=4):
    return classification_report(y_true, y_pred, target_names=target_names, digits=digits )