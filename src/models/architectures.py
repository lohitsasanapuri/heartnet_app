try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential, Model
    from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dropout, Flatten, Dense, GlobalAveragePooling2D, Input
    from tensorflow.keras.applications import MobileNetV2, EfficientNetB0
except ImportError:
    tf = None
    Sequential = object
    Conv2D = MaxPooling2D = Dropout = Flatten = Dense = object
    print("TensorFlow not found. Architecture definitions unavailable.")

def create_cnn_model(input_shape=(137, 310, 1)):
    """
    Standard Model (referred to as Model 1 in notebook)
    """
    model = Sequential()
    model.add(Conv2D(128, (3, 3), activation='relu', input_shape=input_shape))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.25))
    model.add(Conv2D(256, (3, 3), activation='relu'))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.25))
    model.add(Conv2D(128, (3, 3), activation='relu'))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.25))
    model.add(Conv2D(64, (3, 3), activation='relu'))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.5))
    model.add(Flatten())
    model.add(Dense(1024, activation='relu'))
    model.add(Dropout(0.5))
    model.add(Dense(1, activation='sigmoid'))
    return model

def build_model_4(input_shape=(137, 310, 1)):
    model = Sequential([
        Conv2D(128, (3, 3), activation='relu', input_shape=input_shape),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),
        Conv2D(256, (3, 3), activation='relu'),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),
        Conv2D(128, (3, 3), activation='relu'),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),
        Flatten(),
        Dropout(0.5),
        Dense(1, activation='sigmoid')
    ])
    return model

def build_model_5(input_shape=(137, 310, 1)):
    model = Sequential([
        Conv2D(96, (11, 11), activation='relu', input_shape=input_shape),
        MaxPooling2D(pool_size=(3, 3)),
        Dropout(0.25),
        Conv2D(256, (5, 5), activation='relu'),
        MaxPooling2D(pool_size=(3, 3)),
        Conv2D(384, (3, 3), activation='relu'),
        Conv2D(384, (3, 3), activation='relu'),
        Conv2D(256, (3, 3), activation='relu'),
        MaxPooling2D(pool_size=(3, 3)),
        Dropout(0.25),
        Flatten(),
        Dropout(0.5),
        Dense(1, activation='sigmoid')
    ])
    return model

def build_model_6(input_shape=(137, 310, 1)):
    model = Sequential([
        Conv2D(96, (11, 11), activation='relu', input_shape=input_shape),
        MaxPooling2D(pool_size=(3, 3)),
        Conv2D(256, (5, 5), activation='relu'),
        MaxPooling2D(pool_size=(3, 3)),
        Dropout(0.25),
        Conv2D(384, (3, 3), activation='relu'),
        Conv2D(384, (3, 3), activation='relu'),
        Conv2D(256, (3, 3), activation='relu'),
        MaxPooling2D(pool_size=(3, 3)),
        Dropout(0.25),
        Flatten(),
        Dropout(0.5),
        Dense(1, activation='sigmoid')
    ])
    return model

def build_transfer_mobilenet(input_shape=(137, 310, 1)):
    """
    MobileNetV2 Transfer Learning Model.
    Expects (H, W, 1) input, converts to 3 channels internally.
    """
    inputs = Input(shape=input_shape)
    
    # 1. Convert 1-channel to 3-channel (MobileNet expects 3)
    # Simple trick: Learnt convolution or repeating.
    # Using a 3-filter Conv2D with 'same' padding preserves dims (H, W, 3)
    x = Conv2D(3, (3, 3), padding='same')(inputs)
    
    # 2. Base Model (Pre-trained)
    base_model = MobileNetV2(include_top=False, weights='imagenet', input_tensor=x)
    
    # Freeze base model layers (optional, but good for starting)
    # base_model.trainable = False 
    # Actually, for medical imaging, fine-tuning often helps given abundant data? 
    # With small data, freeze. User data status unknown, let's allow fine-tuning of top layers or all.
    # Defaulting to trainable=True for now as user wants high precision and has seemingly enough data for fine-tuning.
    base_model.trainable = True
    
    # 3. Head
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(64, activation='relu')(x)
    x = Dropout(0.5)(x)
    outputs = Dense(1, activation='sigmoid')(x)
    
    model = Model(inputs=inputs, outputs=outputs)
    return model

def build_transfer_efficientnet(input_shape=(137, 310, 1)):
    """
    EfficientNetB0 Transfer Learning Model.
    """
    inputs = Input(shape=input_shape)
    x = Conv2D(3, (3, 3), padding='same')(inputs)
    
    base_model = EfficientNetB0(include_top=False, weights='imagenet', input_tensor=x)
    base_model.trainable = True
    
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(64, activation='relu')(x)
    x = Dropout(0.5)(x)
    outputs = Dense(1, activation='sigmoid')(x)
    
    model = Model(inputs=inputs, outputs=outputs)
    return model

def get_all_models():
    return {
        "CNN_Model_1": create_cnn_model,
        "CNN_Model_4": build_model_4,
        "CNN_Model_5": build_model_5,
        "CNN_Model_6": build_model_6,
        "Transfer_MobileNetV2": build_transfer_mobilenet,
        "Transfer_EfficientNetB0": build_transfer_efficientnet
    }
