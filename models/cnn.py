from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D
from tensorflow.keras.layers import Flatten, Dense

def build_model(num_classes):

    model = Sequential([

        Conv2D(
            32,
            (3,3),
            activation='relu',
            input_shape=(224,224,3)
        ),

        MaxPooling2D(2,2),

        Flatten(),

        Dense(64, activation='relu'),

        Dense(num_classes, activation='softmax')
    ])

    return model