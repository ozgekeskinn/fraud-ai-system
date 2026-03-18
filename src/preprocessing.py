from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import RandomOverSampler

def preprocessing(df):
    scaler=StandardScaler()
    df["Amount"] = scaler.fit_transform(df["Amount"].values.reshape(-1,1))
    df["Time"] = scaler.fit_transform(df["Time"].values.reshape(-1,1))

    # veri ayrımı
    x = df.drop(["Class"], axis = 1)
    y = df["Class"]
    x_train, x_test, y_train, y_test = train_test_split(x,y,test_size = 0.2,random_state=42)

    # oversampling
    randomOS = RandomOverSampler(random_state=42)
    x_train,y_train = randomOS.fit_resample(x_train,y_train)
    return x_train,x_test,y_train,y_test