from collections import Counter

def smooth_prediction(buffer):
    return Counter(buffer).most_common(1)[0][0]