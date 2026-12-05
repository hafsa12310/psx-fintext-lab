# Phase 3: classical baselines

Train 2245 | val 397 | test 291 (test = human gold labels).
Settings chosen on val; test reported once per experiment.

Best by val macro F1: **tfidf_logreg_bal** (test macro F1 **0.754**)

## Results (sorted by val macro F1)

~~~
            experiment  val_macro_f1  test_accuracy  test_macro_f1  test_f1_negative  test_f1_neutral  test_f1_positive
      tfidf_logreg_bal         0.806          0.869          0.754             0.632            0.948             0.683
tfidf_logreg_bal_clean         0.806          0.869          0.754             0.632            0.948             0.683
          tfidf_logreg         0.804          0.876          0.764             0.667            0.949             0.675
         tfidf_svm_bal         0.800          0.873          0.762             0.649            0.946             0.691
   tfidf_svm_bal_clean         0.800          0.876          0.768             0.649            0.948             0.707
     minilm_logreg_bal         0.743          0.849          0.710             0.607            0.948             0.575
              tfidf_nb         0.707          0.852          0.721             0.576            0.937             0.652
              majority         0.275          0.729          0.281             0.000            0.843             0.000
~~~

## Most important words (best model)

~~~
negative: loss, loss profit, operating loss, loss before, gross loss, loss for, 136, taxation loss, comprehensive loss, 2024, accumulated, dividend nil, rupees rupees, 700, loss per
 neutral: report, board meeting, mr, credit of, 30 sep, credit, transmission of, annual, transmission, report for, meeting, general meeting, bank, of quarterly, accounts
positive: profit loss, profit, profit for, interim dividend, earnings, operating profit, 618, profit before, 619, income tax, share, 186, 584, expected, project
~~~

Misclassified test items: 38 of 291

![Confusion matrix](figures/confusion_baseline_best.png)
