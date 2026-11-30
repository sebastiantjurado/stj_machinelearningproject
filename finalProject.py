import sys
import csv
import math
import numpy as np
import pandas as pd
from operator import itemgetter
import time

from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import GradientBoostingClassifier
import joblib
from sklearn.feature_selection import RFE, VarianceThreshold, SelectFromModel
from sklearn.feature_selection import SelectKBest, mutual_info_regression, mutual_info_classif, chi2
from sklearn import metrics, linear_model
from sklearn.model_selection import cross_validate, train_test_split
from sklearn.preprocessing import KBinsDiscretizer, scale, StandardScaler, OneHotEncoder
from imblearn.under_sampling import RandomUnderSampler
from sklearn.dummy import DummyClassifier
from sklearn.metrics import confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

#Handle annoying warnings
import warnings, sklearn.exceptions
warnings.filterwarnings("ignore", category=sklearn.exceptions.ConvergenceWarning)

def naiveBaselineModel(fileName):

    final_data = pd.read_csv(fileName)

    data_np = final_data.drop(columns=["Status"])
    target_np = final_data["Status"]

    scorers = {"Accuracy": "accuracy", "roc_auc": "roc_auc"}

    start_ts = time.time()
    clf = DummyClassifier(strategy="most_frequent")
    scores = cross_validate(estimator=clf, X=data_np, y=target_np, scoring=scorers, cv=5)

    scores_Acc = scores['test_Accuracy']
    print("Naive Classifier Acc: %0.2f (+/- %0.2f)" % (scores_Acc.mean(), scores_Acc.std() * 2))
    scores_AUC = scores['test_roc_auc']
    print("Naive Classifier AUC: %0.2f (+/- %0.2f)" % (scores_AUC.mean(), scores_AUC.std() * 2))
    print("Naive Classifier precision: cannot be calculated, no TP or FP")
    print("Naive Classifier recall: %.02f (+/- %0.2f)" % (0, 0))
    print("CV Runtime:", time.time() - start_ts)

def randomForestModel(fileName, undersample=False, weighted=False):

    final_data = pd.read_csv(fileName)

    data_np = final_data.drop(columns=["log10_Upfront_charges", "rate_of_interest", "Interest_rate_spread", "Status"])
    target_np = final_data["Status"]

    if undersample:
        print("TEST: UNDERSAMPLE")
        rus = RandomUnderSampler()
        data_np, target_np = rus.fit_resample(data_np, target_np)


    scorers = {"Accuracy": "accuracy", "roc_auc": "roc_auc", "precision": "precision", "recall": "recall"}
    start_ts = time.time()

    if weighted:
        print("TEST: WEIGHTED")
        weights = {0.0: 1, 1.0: 4}
        clf = RandomForestClassifier(n_estimators=100, criterion="entropy", max_depth=None, min_samples_split=3, class_weight=weights)
    else:
        if not undersample:
            print("TEST: DEFAULT")
        clf = RandomForestClassifier(n_estimators=100, criterion="entropy", max_depth=None, min_samples_split=3)

    # SciKit Random Forest - Cross Val
    scores = cross_validate(estimator=clf, X=data_np, y=target_np, scoring=scorers, cv=5)

    scores_Acc = scores['test_Accuracy']
    print("Random Forest Acc: %0.2f (+/- %0.2f)" % (scores_Acc.mean(), scores_Acc.std() * 2))
    scores_AUC = scores['test_roc_auc']
    print("Random Forest AUC: %0.2f (+/- %0.2f)" % (scores_AUC.mean(), scores_AUC.std() * 2))
    scores_Precision = scores["test_precision"]
    print("Random Forest precision: %.02f (+/- %0.2f)" % (scores_Precision.mean(), scores_Precision.std() * 2))
    scores_Recall = scores["test_recall"]
    print("Random Forest recall: %.02f (+/- %0.2f)" % (scores_Recall.mean(), scores_Recall.std() * 2))
    print("CV Runtime:", time.time() - start_ts)

def gradientBoostModel(fileName, undersample=False):

    final_data = pd.read_csv(fileName)

    data_np = final_data.drop(columns=["log10_Upfront_charges", "rate_of_interest", "Interest_rate_spread", "Status"])
    target_np = final_data["Status"]

    if undersample:
        print("TEST: UNDERSAMPLE")
        rus = RandomUnderSampler()
        data_np, target_np = rus.fit_resample(data_np, target_np)


    scorers = {"Accuracy": "accuracy", "roc_auc": "roc_auc", "precision": "precision", "recall": "recall"}
    start_ts = time.time()


    if not undersample:
        print("TEST: DEFAULT")

    clf = GradientBoostingClassifier(loss="log_loss", learning_rate=.5, n_estimators=100, criterion="friedman_mse", max_depth=3, min_samples_split=3)

    # SciKit GradientBoost - Cross Val
    scores = cross_validate(estimator=clf, X=data_np, y=target_np, scoring=scorers, cv=5)

    scores_Acc = scores['test_Accuracy']
    print("GradientBoost Acc: %0.2f (+/- %0.2f)" % (scores_Acc.mean(), scores_Acc.std() * 2))
    scores_AUC = scores['test_roc_auc']
    print("GradientBoost AUC: %0.2f (+/- %0.2f)" % (scores_AUC.mean(), scores_AUC.std() * 2))
    scores_Precision = scores["test_precision"]
    print("GradientBoost precision: %.02f (+/- %0.2f)" % (scores_Precision.mean(), scores_Precision.std() * 2))
    scores_Recall = scores["test_recall"]
    print("GradientBoost recall: %.02f (+/- %0.2f)" % (scores_Recall.mean(), scores_Recall.std() * 2))
    print("CV Runtime:", time.time() - start_ts)

def logisticRegressionModel(fileName, undersample=False, weighted=False):

    final_data = pd.read_csv(fileName)

    data_np = final_data.drop(columns=["log10_Upfront_charges", "rate_of_interest", "Interest_rate_spread", "Status"])
    target_np = final_data["Status"]

    if undersample:
        print("TEST: UNDERSAMPLE")
        rus = RandomUnderSampler()
        data_np, target_np = rus.fit_resample(data_np, target_np)


    scorers = {"Accuracy": "accuracy", "roc_auc": "roc_auc", "precision": "precision", "recall": "recall"}
    start_ts = time.time()

    if weighted:
        print("TEST: WEIGHTED")
        weights = {0.0: 1, 1.0: 4}
        clf = LogisticRegression(class_weight=weights)

        sel = SelectFromModel(clf, prefit=False, threshold='mean', max_features=None)

        fit_mod=sel.fit(data_np, target_np)
        sel_idx=fit_mod.get_support()

        print(sel_idx)

        header = list(data_np.columns)

        print(header)

        temp = []
        temp_idx = []
        temp_del = []
        for i in range(len(header)):
            if sel_idx[i] == 1:  # Selected Features get added to temp header
                temp.append(header[i])
                temp_idx.append(i)
            else:  # Indexes of non-selected features get added to delete array
                temp_del.append(i)
        print('Selected', temp)
        print('Features (total/selected):', len(header), len(temp))
        print('\n')

    else:
        if not undersample:
            print("TEST: DEFAULT")
        clf = LogisticRegression()

    # SciKit GradientBoost - Cross Val
    scores = cross_validate(estimator=clf, X=data_np, y=target_np, scoring=scorers, cv=5)

    scores_Acc = scores['test_Accuracy']
    print("LogisticRegression Acc: %0.2f (+/- %0.2f)" % (scores_Acc.mean(), scores_Acc.std() * 2))
    scores_AUC = scores['test_roc_auc']
    print("LogisticRegression AUC: %0.2f (+/- %0.2f)" % (scores_AUC.mean(), scores_AUC.std() * 2))
    scores_Precision = scores["test_precision"]
    print("LogisticRegression precision: %.02f (+/- %0.2f)" % (scores_Precision.mean(), scores_Precision.std() * 2))
    scores_Recall = scores["test_recall"]
    print("LogisticRegression recall: %.02f (+/- %0.2f)" % (scores_Recall.mean(), scores_Recall.std() * 2))
    print("CV Runtime:", time.time() - start_ts)

def mlpNeuralNetworkModel(fileName, undersample=False):

    final_data = pd.read_csv(fileName)

    data_np = final_data.drop(columns=["log10_Upfront_charges", "rate_of_interest", "Interest_rate_spread", "Status"])
    target_np = final_data["Status"]

    if undersample:
        print("TEST: UNDERSAMPLE")
        rus = RandomUnderSampler()
        data_np, target_np = rus.fit_resample(data_np, target_np)


    scorers = {"Accuracy": "accuracy", "roc_auc": "roc_auc", "precision": "precision", "recall": "recall"}
    start_ts = time.time()


    if not undersample:
        print("TEST: DEFAULT")
    clf = MLPClassifier(hidden_layer_sizes=(25,))

    # SciKit GradientBoost - Cross Val
    scores = cross_validate(estimator=clf, X=data_np, y=target_np, scoring=scorers, cv=5)

    scores_Acc = scores['test_Accuracy']
    print("MLPClassifier Acc: %0.2f (+/- %0.2f)" % (scores_Acc.mean(), scores_Acc.std() * 2))
    scores_AUC = scores['test_roc_auc']
    print("MLPClassifier AUC: %0.2f (+/- %0.2f)" % (scores_AUC.mean(), scores_AUC.std() * 2))
    scores_Precision = scores["test_precision"]
    print("MLPClassifier precision: %.02f (+/- %0.2f)" % (scores_Precision.mean(), scores_Precision.std() * 2))
    scores_Recall = scores["test_recall"]
    print("MLPClassifier recall: %.02f (+/- %0.2f)" % (scores_Recall.mean(), scores_Recall.std() * 2))
    print("CV Runtime:", time.time() - start_ts)

if __name__ == "__main__":
    fileName = "loanDataRegressed.csv"

    """
    naiveBaselineModel(fileName)
    print()
    randomForestModel(fileName)
    print()
    randomForestModel(fileName, undersample=True)
    print()
    randomForestModel(fileName, weighted=True)
    print()
    gradientBoostModel(fileName)
    print()
    gradientBoostModel(fileName, undersample=True)
    print()
    mlpNeuralNetworkModel(fileName)
    print()
    mlpNeuralNetworkModel(fileName, undersample=True)
    print()
    logisticRegressionModel(fileName)
    print()
    logisticRegressionModel(fileName, undersample=True)
    print()
    """
    logisticRegressionModel(fileName, weighted=True)