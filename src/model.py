from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

def build_model():
    model = Sequential()
    model.add(Dense(32,activation="relu",input_shape=(30,)))
    model.add(Dense(16,activation="relu"))
    model.add(Dense(8,activation="relu"))
    model.add(Dense(1,activation="sigmoid"))

    model.compile(
        optimizer = "adam",
        loss = "binary_crossentropy",
        metrics = ['accuracy']
    )
    return model