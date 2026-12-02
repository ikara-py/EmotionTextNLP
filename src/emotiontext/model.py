from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def metrics(val, pred, average='weighted'):
    accuracy = accuracy_score(val, pred)
    precision = precision_score(val, pred, average=average)
    recall = recall_score(val, pred, average=average)
    f1 = f1_score(val, pred, average=average)

    return accuracy, precision, recall, f1