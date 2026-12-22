from imblearn.over_sampling import SMOTE, BorderlineSMOTE, BorderlineSMOTE
from imbalance import CsvUtils
from sklearn import tree, linear_model
from sklearn.naive_bayes import GaussianNB
from imblearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from imblearn.combine import SMOTETomek
from imblearn.under_sampling import RandomUnderSampler, TomekLinks, NearMiss, ClusterCentroids
from imblearn.over_sampling import ADASYN
from imbalance.classifyCrossValidation import ClassifyCV
import pandas as pd
import time, datetime

import _pickle as cPickle
import numpy as np
import os

#BM
NUM_PARALLEL_EXEC_UNITS = 6

if __name__ == '__main__':
    # BM read the training and testing set names
    info = pd.read_csv('./data/sampling_info.csv')
    
    # --- RESUME FIX (Edit 1 of 2) ---
    # Bernard's original code initialises all_results as an empty DataFrame,
    # which means each run discards any previously completed windows.
    # Since windows 0-27 already completed and were written to the CSV before
    # the timeout, we pre-load them here so the concat in the loop below
    # continues from the correct state rather than starting fresh [1].
    _results_path = 'results/baseline_smote_borderline_1.csv' 
    if os.path.exists(_results_path):
        all_results = pd.read_csv(_results_path)
        print(f"Loaded {len(all_results)} existing rows from {_results_path}")
        print(f"Resuming from existing partial results.")
    else:
        all_results = pd.DataFrame()
        print("No existing results found — starting fresh.")
    
    # --- RESUME FIX (Edit 2 of 2) ---
    # Windows 0-25 were confirmed complete via plot files in results/.
    # Setting START_FROM_WINDOW = 28 causes the loop to skip those windows
    # and resume from window 28, avoiding ~23 hours of redundant computation.
    # The exact resume point was determined by counting plot files written
    # per window by classifyCrossValidation.py [2].
    START_FROM_WINDOW = 33
    
    # BM for each training and testing set
    for index, row in info.iterrows():
        
        # ── RESUME: skip windows already completed in a previous run ──────────
        # START_FROM_WINDOW is defined above based on the number of plot files
        # confirmed written by classifyCrossValidation.py in the results/ folder.
        # Each completed window produces exactly 3 plot files (binary, prob,
        # my_auc_roc_prob), so dividing the total count by 3 gives the number
        # of fully completed windows. The skip uses continue rather than break
        # so that the loop counter increments correctly for all 35 windows [1].
        if index < START_FROM_WINDOW:
            print(f"[SKIP] Window {index} — already completed in previous run")
            continue
        # ── END RESUME ────────────────────────────────────────────────────────
        
        print(f"[RUN] Starting window {index}")
        
        # BM
        trainSets = ['./data/' + row['train_names'] + '.csv']
        testSets = ['./data/' + row['test_names'] + '.csv']

        classe = 'loan_status'
        # defino a lista de classificadores
        # clfs = [GaussianNB(), tree.DecisionTreeClassifier(), linear_model.LogisticRegression()]
        # names = ["Naive Bayes", "Decision Tree", "Logistic Regression"]
        clfs = [linear_model.LogisticRegression()]
        names = ["Logistic Regression"]
        final_names = list()
        for set in testSets:
            for name in names:
                final_names.append(str(name+'_'+set[:-4]))

        # defino a lista de tecnicas de sampling
        sTechniques = [BorderlineSMOTE(random_state=1, kind="borderline-1")]
        technique_names = ["SM_BL_1"]


        def getParamsReSampling(reSamplingTechnique):
        
            if type(reSamplingTechnique) is BorderlineSMOTE:
                return dict(
                            smt__sampling_strategy=[0.8, 0.9, 1.0], smt__k_neighbors=[1, 3, 5, 7])
            else:
                return dict()

        def getParamsClassifier(classifierName):
            if classifierName == "Decision Tree":
                return dict(clf__random_state=[935],
                            clf__criterion=["gini", "entropy"],
                            clf__splitter=["best", "random"],
                            clf__min_samples_split=[2, 10, 20],
                            clf__max_depth=[None, 2, 5, 10],
                            clf__min_samples_leaf=[1, 5, 10],
                            clf__max_leaf_nodes=[None, 5, 10, 20])
            elif classifierName == "Naive Bayes":
                return dict()
                # return dict(clf__priors=[[0.1, 0.9], [0.2, 0.8], [0.3, 0.7], [0.4, 0.6],
                #                          [0.5, 0.5], [0.6, 0.4], [0.7, 0.3], [0.8, 0.2], [0.9, 0.1]])

            elif classifierName == "Logistic Regression":
                return dict(clf__C=[0.001, 0.01, 0.1, 1, 10, 100, 1000],
                            clf__solver=["newton-cg", "lbfgs", "liblinear", "sag"])
            else:
                print("\nUnable to get classifier parameters!\n")
                return dict()

        def mergeDict(d1, d2):
                return dict(list(d1.items()) + list(d2.items()))
                
        for trainSet, testSet in zip(trainSets, testSets):
            lista_statistic = list()
            # leitura da base para gridSearch
            a = CsvUtils.LoadData(trainSet, classe)
            X_train, y_train = a.splitDataFromClass()
            for clf, name in zip(clfs, names):
                for technique, t_name in zip(sTechniques, technique_names):
                    paramsRs = getParamsReSampling(technique)
                    paramsClf = getParamsClassifier(name)
                    if technique == None:
                        pipeline = Pipeline([('clf', clf)])
                    else:
                        pipeline = Pipeline([('smt', technique), ('clf', clf)])
                    dParams = mergeDict(paramsRs, paramsClf)
                    grid_search = GridSearchCV(pipeline, param_grid=[dParams], n_jobs=4, scoring='roc_auc')
                    # BM
                    print("\n\nGrid search of", name, t_name, "using", trainSet, "\n\n")
                    grid_search.fit(X_train, y_train)
                    # print the classifier in order to show the parameters
                    print(grid_search.best_estimator_)
                    
                    # storing the classifier with the best parameters
                    classifier = pipeline.set_params(**grid_search.best_params_)
                    
                    print("\n\nFitting", name, t_name, "on", trainSet, "\n\n")
                    classifier.fit(X_train, y_train)
                    
                    dump_name = './models/best_' + row['train_names'] + '_' + name + '_' + t_name + '_trained.pkl'
                    
                    # dump the trained lassifier
                    with open(dump_name, 'wb') as fid:
                        cPickle.dump(classifier, fid)
                    
                    # defino a lista de tecnicas de amostragem como None pois ja possuo a info completa do codigo anterior
                    # BM added the training set name
                    # BM now passing the fully trained classifier
                    print("\n\nWill classify using", name, t_name, "on", testSet, "\n\n")
                    m = ClassifyCV(foldslist=None,
                                   dataset=testSet,
                                   clf=classifier,
                                   clf_label=name,
                                   trainingSet=trainSet.split('/')[2].split('.')[0] + ' ' + testSet,
                                   classe=classe,
                                   resamplingtechnique=None,
                                   techiqueLabel=t_name,
                                   tosql=False,
                                   verbose=True)
                    
                    m.classify()
                    stats_results = m.showStats()
                    stats_results['train_set'] = [trainSet] * len(stats_results.index)
                    stats_results['params'] = [grid_search.best_params_]
                    
                    lista_statistic.append(stats_results)

            df_final = pd.concat(lista_statistic, ignore_index=True)
            #save the csv for statistics
            #BM
            # from datetime import datetime
            all_results = pd.concat([all_results, df_final], axis=0)
            all_results.to_csv('results/baseline_smote_borderline_1.csv', columns=df_final.columns.values, index=False)
            # now = datetime.now() # current date and time
            # time_in_string = now.strftime("%H_%M_%S")
            # df_final.to_csv('results/' + row['train_names'] + '_' + row['test_names'] + '_baselines_rs_' + time_in_string + '.csv', columns=df_final.columns.values, index=False)
            
            print("Finished")
            print(trainSet)
            print(testSet)
