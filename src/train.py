import preprocess
from sklearn.ensemble import RandomForestClassifier
import lightgbm as lgb
from sklearn.metrics import accuracy_score
import pandas as pd
import xgboost as xgb

def Train_Rf(path):
    df = preprocess.Load_and_Preprocess(path)
    X, y = preprocess.Split_data(df)


    rf = RandomForestClassifier(
        n_estimators=800,
        max_depth=10,
        min_samples_leaf=2,
        min_samples_split=4,
        max_features='sqrt',
        oob_score=True,
        random_state=7
    )
    rf.fit(X, y)


    return rf

def Train_LightGBM(path):
    df = preprocess.Load_and_Preprocess(path)
    X, y = preprocess.Split_data(df)
    train_data = lgb.Dataset(X, label=y)
    
    params = {
    'objective': 'binary',
    'boosting_type': 'gbdt',
    'learning_rate': 0.02,   # smaller steps, smoother training
    'num_leaves': 31,
    'n_estimators': 1500,    # more trees for smaller steps
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'min_child_samples': 30, # regularization
    'lambda_l1': 0.5,        # lasso penalty
    'lambda_l2': 0.5,        # ridge penalty
    'is_unbalance': True,
    'random_state': 42
}
    
    model = lgb.train(
    params,
    train_data,
    num_boost_round=1500,
    )   
    return model    

def Train_XG(path):
    df = preprocess.Load_and_Preprocess(path)
    X, y = preprocess.Split_data(df)

    model = xgb.XGBClassifier(
        objective='binary:logistic',
        n_estimators=800,
        learning_rate=0.03,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,      # L2 regularization
        reg_alpha=0.0,       # L1 regularization
        random_state=42,
        tree_method='hist',  # faster histogram method
        use_label_encoder=False,
        eval_metric='logloss'
    )

    model.fit(X, y)
    return model


path = "data/train.csv"

rf = Train_Rf(path)

model = Train_LightGBM("data/train.csv")

xg = Train_XG(path)

test_df = preprocess.Load_Data("data/test.csv")
ID = test_df['PassengerId']

test_df = preprocess.Load_and_Preprocess( "data/test.csv")

X, y = preprocess.Split_data(preprocess.Load_and_Preprocess("data/train.csv"))


xg_pred = xg.predict(test_df)

print(xg_pred)
'''
preds_1 = model.predict(test_df)
preds_2 = rf.predict_proba(test_df)[:, 1]
preds = (preds_1 + preds_2) / 2
preds_binary = (preds > 0.5).astype(bool)
'''



 
submission = pd.DataFrame({
    'PassengerId': ID,
    'Transported': xg_pred.astype(bool)
})



submission.to_csv("Submission4.csv", index=False)