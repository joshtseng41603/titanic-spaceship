import os
import matplotlib.pyplot as plt


import pandas as pd
import numpy as np 
 


'''
Use for load data
'''

def Load_Data(path):
    df = pd.read_csv(path)
    return df


'''
Cabin is in the format of deck/num/side
for example:
A/123/P
where P means the port side 
S means the starboard side
'''

'''
def Sum_Spending(df):
    spend = ['RoomService' ,'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck']
    df['Total_Spending'] = df[spend].sum(axis=1)
'''


def Process_Cabin(df):
    df['Deck'] = df['Cabin'].str.split('/').str[0]
    df['Num'] = df['Cabin'].str.split('/').str[1]
    df['Side'] = df['Cabin'].str.split('/').str[2]
    df.drop(columns=['Cabin'], inplace=True)

def Enchod_Deck(df):

    df = pd.get_dummies(df, columns=['Deck'])
    return df

def Encode_Side(df):
    df['Side'] = df['Side'].map({'P': 1, 'S': 0})
    
def Get_Group(df):
    df['Group'] = df['PassengerId'].str[:4]
    df.drop(columns='PassengerId', inplace=True)
    df['GroupSize'] = df.groupby('Group')['Group'].transform('count')
    df.drop(columns=['Group'], inplace=True)
    df['Solo'] = (df['GroupSize'] == 1).astype(int)
    
def Encode_Destination(df):
    df = pd.get_dummies(df, columns=['Destination'])
    return df

def Encode_HomePlanet(df):
    df = pd.get_dummies(df, columns=['HomePlanet'])
    return df

def Combine_spend(df):
    luxury_cols = ['RoomService', 'Spa', 'VRDeck']
    basic_cols = ['FoodCourt', 'ShoppingMall']
    df['LuxurySpend'] = df[luxury_cols].sum(axis=1)
    df['BasicSpend'] = df[basic_cols].sum(axis=1)
    df['LuxuryMinusBasic'] = df['LuxurySpend'] - df['BasicSpend']
    df.drop(columns=luxury_cols, inplace=True)
    df.drop(columns=basic_cols, inplace=True)

def Handle_CryoSleep_Null(df):
    df.loc[(df['LuxurySpend'] == 0) & (df['BasicSpend'] == 0) & (df['CryoSleep'].isna()), 'CryoSleep'] = True
    df.loc[(df['CryoSleep'].isna()), 'CryoSleep'] = False

def Handle_VIP_Null(df):
    df.loc[(df['Age'] < 20) & (df['VIP'].isna()), 'VIP'] = False
    lux_median = df['LuxurySpend'].median()
    basic_median = df['BasicSpend'].median()
    df.loc[(df['VIP'].isna() & (df['LuxurySpend'] > lux_median) | df['BasicSpend'] > basic_median), 'VIP'] = True
    df['VIP'] = df['VIP'].fillna(False)
def Handle_Age_Null():
    return

def Get_Kid_Status(df):
    df['LikelyKid'] = ((df['Age'].notna() & (df['Age'] < 20)) | ((df['Age'].isna()) & (df['GroupSize'] > 2) & (df['LuxurySpend'] < 200))).astype(int)

def Preprocess(df):
    df.drop(columns=['Name'], inplace=True)
    Process_Cabin(df)
    Combine_spend(df)
    Get_Group(df)
    Encode_Side(df)
    df = Encode_Destination(df)
    df= Encode_HomePlanet(df)
    df = Enchod_Deck(df)
    df['CryoSleep'] = df['CryoSleep'].astype('boolean')
    df['VIP'] = df['VIP'].astype('boolean')
    df['Num'] = pd.to_numeric(df['Num'], errors='coerce')
    Handle_CryoSleep_Null(df)
    Handle_VIP_Null(df)
    Get_Kid_Status(df)
    return df

def Split_data(df):
    X = df.drop(columns=['Transported'])
    y = df['Transported'].astype(int)
    return X, y

def Load_and_Preprocess(path):
    df = Load_Data(path)
    df = Preprocess(df)
    return df
