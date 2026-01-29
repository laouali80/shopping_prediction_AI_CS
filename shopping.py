import csv
import sys

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

TEST_SIZE = 0.4


def main():

    # Check command-line arguments
    if len(sys.argv) != 2:
        sys.exit("Usage: python shopping.py data")

    # Load data from spreadsheet and split into train and test sets
    evidence, labels = load_data(sys.argv[1])
    X_train, X_test, y_train, y_test = train_test_split(
        evidence, labels, test_size=TEST_SIZE
    )

    # Train model and make predictions
    model = train_model(X_train, y_train)
    predictions = model.predict(X_test)
    sensitivity, specificity = evaluate(y_test, predictions)

    # Print results
    print(f"Correct: {(y_test == predictions).sum()}")
    print(f"Incorrect: {(y_test != predictions).sum()}")
    print(f"True Positive Rate: {100 * sensitivity:.2f}%")
    print(f"True Negative Rate: {100 * specificity:.2f}%")


def load_data(filename):
    """
    Load shopping data from a CSV file `filename` and convert into a list of
    evidence lists and a list of labels. Return a tuple (evidence, labels).

    evidence should be a list of lists, where each list contains the
    following values, in order:
        - Administrative, an integer
        - Administrative_Duration, a floating point number
        - Informational, an integer
        - Informational_Duration, a floating point number
        - ProductRelated, an integer
        - ProductRelated_Duration, a floating point number
        - BounceRates, a floating point number
        - ExitRates, a floating point number
        - PageValues, a floating point number
        - SpecialDay, a floating point number
        - Month, an index from 0 (January) to 11 (December)
        - OperatingSystems, an integer
        - Browser, an integer
        - Region, an integer
        - TrafficType, an integer
        - VisitorType, an integer 0 (not returning) or 1 (returning)
        - Weekend, an integer 0 (if false) or 1 (if true)

    labels should be the corresponding list of labels, where each label
    is 1 if Revenue is true, and 0 otherwise.
    """

    with open(filename, "r", newline="") as csv_file:
        csv_reader = csv.reader(csv_file)

        # skip the first row (header)
        next(csv_reader)

        evidence = []
        labels = []
        iteration_index = [i for i in range(17)]
        int_index = [0, 2, 4, 11, 12, 13, 14]
        float_index = [1, 3, 5, 6, 7, 8, 9]
        # print(index_interation)
        months_set = [
            "Jan",
            "Feb",
            "Mar",
            "Apr",
            "May",
            "June",
            "Jul",
            "Aug",
            "Sep",
            "Oct",
            "Nov",
            "Dec",
        ]

        for line in csv_file:
            # rstrip() remove the white space and new line
            # split(",") looks for "," in the csv file and seperate the values into a list
            row = line.rstrip().split(",")

            # Debugging
            # i += 1
            # if i > 3:
            #     break
            # print(row[10])
            row[10] = months_set.index(row[10])

            for i in iteration_index:
                if i in int_index:
                    row[i] = int(row[i])
                elif i in float_index:
                    row[i] = float(row[i])

            row[-3] = 1 if row[-3] == "Returning_Visitor" else 0
            row[-2] = 1 if row[-2] == "TRUE" else 0

            evidence.append(row[:-1])
            labels.append(1 if row[-1] == "TRUE" else 0)

        # print(labels[0])

        return (evidence, labels)


def train_model(evidence, labels):
    """
    Given a list of evidence lists and a list of labels, return a
    fitted k-nearest neighbor model (k=1) trained on the data.
    """

    model = KNeighborsClassifier(n_neighbors=1)

    return model.fit(evidence, labels)


def evaluate(labels, predictions):
    """
    Given a list of actual labels and a list of predicted labels,
    return a tuple (sensitivity, specificity).

    Assume each label is either a 1 (positive) or 0 (negative).

    `sensitivity` should be a floating-point value from 0 to 1
    representing the "true positive rate": the proportion of
    actual positive labels that were accurately identified.

    `specificity` should be a floating-point value from 0 to 1
    representing the "true negative rate": the proportion of
    actual negative labels that were accurately identified.


    Sensitivity	= true positives / total actual positives =  TP / (TP + FN)
    Specificity	= true negatives / total actual negatives = TN / (TN + FP)
    """

    true_positive = 0
    true_negative = 0
    total_positive = 0
    total_negative = 0

    for actual, predicted in zip(labels, predictions):

        if actual == 1:
            total_positive += 1
            if predicted == 1:
                true_positive += 1

        elif actual == 0:
            total_negative += 1
            if predicted == 0:
                true_negative += 1

    sensitivity = true_positive / total_positive if total_positive else 0
    specificity = true_negative / total_negative if total_negative else 0

    return sensitivity, specificity


if __name__ == "__main__":
    main()
