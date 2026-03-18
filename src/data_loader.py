import pandas as pd
import os 

def dataLoader():
    basePath = os.path.dirname(os.path.dirname(__file__))
    dataPath = os.path.join(basePath,"data","creditcard.csv")

    df = pd.read_csv(dataPath)
    veriBoyutu = df.shape
    featureSayisi = len(df.columns)  
    fraudOrani = df["Class"].mean()
    return df