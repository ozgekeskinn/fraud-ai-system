from src.model import build_model
from src.preprocessing import preprocessing
from src.data_loader import dataLoader

def trainer():
    df = dataLoader()
    X_train, X_test, y_train, y_test = preprocessing(df)
    model = build_model()

    history=model.fit(
        X_train,
        y_train,
        epochs=10,
        batch_size=2048,
        validation_data=(X_test,y_test)
    )
    return model,history,X_test,y_test