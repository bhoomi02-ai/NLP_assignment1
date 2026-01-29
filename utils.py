# CS505: NLP - Spring 2026

def calculate_accuracy(predictions, labels):
    if len(predictions) == 0:
        return 0.0
    
    correct = sum(1 for p, l in zip(predictions, labels) if p == l)
    return correct / len(predictions)

def macro_f1(predictions, labels, num_classes=4):
    # TODO: implement the macro-F1 score.
    # Recall that this involves computing the F1 score separately for
    # each label, and then taking the macroaverage. Return the macro-F1
    # score as a floating-point number.
    # STUDENT START --------------------------------------
    f1_scores = []
    
    for class_idx in range(num_classes):
        # True Positives: predicted class_idx AND actual is class_idx
        tp = sum(1 for p, l in zip(predictions, labels) if p == class_idx and l == class_idx)
        
        # False Positives: predicted class_idx BUT actual is NOT class_idx
        fp = sum(1 for p, l in zip(predictions, labels) if p == class_idx and l != class_idx)
        
        # False Negatives: predicted NOT class_idx BUT actual is class_idx
        fn = sum(1 for p, l in zip(predictions, labels) if p != class_idx and l == class_idx)
        
        # Precision: TP / (TP + FP)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        
        # Recall: TP / (TP + FN)
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        
        # F1: 2 * (precision * recall) / (precision + recall)
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        
        f1_scores.append(f1)
    
    # Macro-average: simple average of F1 scores
    macro_f1_score = sum(f1_scores) / len(f1_scores) if len(f1_scores) > 0 else 0.0
    
    return macro_f1_score
    # STUDENT END -------------------------------------------