import pandas as pd

from PIL import Image

import matplotlib.pyplot as plt

import matplotlib.image as mpimg

import cv2

import numpy as np

import os

from tqdm import tqdm

import seaborn as sns

import tensorflow as tf

from tensorflow import keras

from tensorflow.keras.models import Sequential

from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dropout, Flatten, Dense

from tensorflow.keras.optimizers import Adam

from tensorflow.keras.callbacks import EarlyStopping, LearningRateScheduler, ReduceLROnPlateau

from tensorflow.keras.utils import plot_model

from sklearn.model_selection import train_test_split

from sklearn.metrics import classification_report, confusion_matrix,f1_score, accuracy_score

from sklearn.metrics import roc_curve, auc, precision_score, recall_score

from sklearn.utils.class_weight import compute_class_weight

from google.colab import drive

drive.mount('/content/drive')
input_path_Train = '/content/drive/MyDrive/Intro to Deep Learning/Final Project/Processed Data/Train Data/'

input_path_Test = '/content/drive/MyDrive/Intro to Deep Learning/Final Project/Processed Data/Test Data/'



#input_path_Train = '//content/drive/MyDrive/Final Project/Processed Data/Train Data/'

#input_path_Test = '/content/drive/MyDrive/Final Project/Processed Data/Test Data/'

#input_path_model = '/content/drive/MyDrive/Final Project/Model'

output_directory_train = '/content/drive/MyDrive/Intro to Deep Learning/Final Project/Processed Data/Train Data/'

df_train_Preprocess = pd.read_csv(os.path.join(output_directory_train,'Train_Prepocess_REF_df.csv'))

df_test_Preprocess = pd.read_csv(input_path_Test + 'Test_Prepocess_REF_gray.csv')
df_train_Preprocess


df_train_label = df_train_Preprocess['label']

df_test_label = df_test_Preprocess['label']
np_train = np.load(input_path_Train+'Train_Gray.npy')

np_test = np.load(input_path_Test+'Test_Gray.npy')
np_train_y = df_train_Preprocess['label'].map({'normal':0, 'abnormal':1})

np_test_y = df_test_Preprocess['label'].map({-1:0, 1:1})
# Get unique file names

unique_file_names = df_train_Preprocess['file_name'].unique()



# Split file names into 80% training and 20% validation

train_file_names, val_file_names = train_test_split(unique_file_names, test_size=0.2, random_state=42)



# Create training and validation DataFrames

train_df = df_train_Preprocess[df_train_Preprocess['file_name'].isin(train_file_names)]

val_df = df_train_Preprocess[df_train_Preprocess['file_name'].isin(val_file_names)]



# Save or inspect the results

print("Training set size:", train_df.shape)

print("Validation set size:", val_df.shape)
val_df['Unnamed: 0.1']
train_df['Unnamed: 0.1']
x_train = np_train[train_df['Unnamed: 0.1'].unique()]

x_val = np_train[val_df['Unnamed: 0.1'].unique()]

y_train = np_train_y[train_df['Unnamed: 0.1'].unique()]

y_val = np_train_y[val_df['Unnamed: 0.1'].unique()]

x_test = np_test

y_test = np_test_y
np.save(input_path_Train+'x_train_g.npy', x_train)

np.save(input_path_Train+'x_val_g.npy', x_val)

np.save(input_path_Test+'x_test_g.npy', x_test)

np.save(input_path_Train+'y_train_g.npy', y_train)

np.save(input_path_Train+'y_val_g.npy', y_val)

np.save(input_path_Test+'y_test_g.npy', y_test)
x_train = np.load(input_path_Train+'x_train_g.npy')

x_val = np.load(input_path_Train+'x_val_g.npy')

x_test = np.load(input_path_Test+'x_test_g.npy')

y_train = np.load(input_path_Train+'y_train_g.npy')

y_val = np.load(input_path_Train+'y_val_g.npy')

y_test = np.load(input_path_Test+'y_test_g.npy')
x_train[0]
x_train[-2]
y_train[0]
y_train[-2]
np.random.seed(42)



permutation = np.random.permutation(x_train.shape[0])

x_train = x_train[permutation]

y_train = y_train[permutation]



permutation = np.random.permutation(x_val.shape[0])

x_val = x_val[permutation]

y_val = y_val[permutation]
x_train = x_train.astype("float32") / 255

x_val = x_val.astype("float32") / 255

x_test = x_test.astype("float32") / 255

# Reshape to add the last dimension

x_train = x_train.reshape(-1, 137, 310, 1)

x_val = x_val.reshape(-1, 137, 310, 1)

x_test = x_test.reshape(-1, 137, 310, 1)
#del df_train_Preprocess, df_test_Preprocess
def build_model_4(input_shape):

    model = Sequential([

        # Convolutional Layer 1

        Conv2D(128, (3, 3), activation='relu', input_shape=input_shape),

        MaxPooling2D(pool_size=(2, 2)),

        Dropout(0.25),



        # Convolutional Layer 2

        Conv2D(256, (3, 3), activation='relu'),

        MaxPooling2D(pool_size=(2, 2)),

        Dropout(0.25),



        # Convolutional Layer 3

        Conv2D(128, (3, 3), activation='relu'),

        MaxPooling2D(pool_size=(2, 2)),

        Dropout(0.25),



        # Convolutional Layer 4

        Conv2D(64, (3, 3), activation='relu'),

        MaxPooling2D(pool_size=(2, 2)),

        Dropout(0.25),



        # Fully Connected Layers

        Flatten(),

        Dropout(0.5),



        Dense(1, activation='sigmoid')  # Binary classification

    ])

    return model



def build_model_5(input_shape):

    model = Sequential([

        # Convolutional Layer 1

        Conv2D(96, (11, 11), activation='relu', input_shape=input_shape),

        MaxPooling2D(pool_size=(3, 3)),

        Dropout(0.25),



        # Convolutional Layer 2

        Conv2D(256, (5, 5), activation='relu'),

        MaxPooling2D(pool_size=(3, 3)),



        # Convolutional Layer 3

        Conv2D(384, (3, 3), activation='relu'),



        # Convolutional Layer 4

        Conv2D(384, (3, 3), activation='relu'),



        # Convolutional Layer 5

        Conv2D(256, (3, 3), activation='relu'),

        MaxPooling2D(pool_size=(3, 3)),

        Dropout(0.25),



        # Fully Connected Layers

        Flatten(),

        Dropout(0.5),

        Dense(1, activation='sigmoid')  # Binary classification

    ])

    return model



def build_model_6(input_shape):

    model = Sequential([

        # Convolutional Layer 1

        Conv2D(96, (11, 11), activation='relu', input_shape=input_shape),

        MaxPooling2D(pool_size=(3, 3)),



        # Convolutional Layer 2

        Conv2D(256, (5, 5), activation='relu'),

        MaxPooling2D(pool_size=(3, 3)),

        Dropout(0.25),



        # Convolutional Layer 3

        Conv2D(384, (3, 3), activation='relu'),



        # Convolutional Layer 4

        Conv2D(384, (3, 3), activation='relu'),



        # Convolutional Layer 5

        Conv2D(256, (3, 3), activation='relu'),

        MaxPooling2D(pool_size=(3, 3)),

        Dropout(0.25),



        # Fully Connected Layers

        Flatten(),

        Dropout(0.5),

        Dense(1, activation='sigmoid')  # Binary classification

    ])

    return model





# Define the CNN model based on the provided architecture

def create_cnn_model(input_shape):

    model = Sequential()



    # Input shape based on the spectrogram dimensions (137x310 assumed here)

    model.add(Conv2D(128, (3, 3), activation='relu', input_shape=input_shape))

    model.add(MaxPooling2D(pool_size=(2, 2)))

    model.add(Dropout(0.25))



    # Convolutional Layer 2

    model.add(Conv2D(256, (3, 3), activation='relu'))

    model.add(MaxPooling2D(pool_size=(2, 2)))

    model.add(Dropout(0.25))



    # Convolutional Layer 3

    model.add(Conv2D(128, (3, 3), activation='relu'))

    model.add(MaxPooling2D(pool_size=(2, 2)))

    model.add(Dropout(0.25))



    # Convolutional Layer 4

    model.add(Conv2D(64, (3, 3), activation='relu'))

    model.add(MaxPooling2D(pool_size=(2, 2)))

    model.add(Dropout(0.5))



    # Flatten the output

    model.add(Flatten())

    model.add(Dense(1024, activation='relu'))

    model.add(Dropout(0.5))



    # Final classification layer for binary classification (normal vs abnormal)

    model.add(Dense(1, activation='sigmoid'))



    return model
def predict_value(model, x , threshold = 0.5):

  y = []

  for xi in x:

    y_pred = model.predict(xi)

    y_pred = np.where(y_pred > threshold, 1, 0)

    y.append(y_pred)

  return y



def predict_value_single(model, x, threshold = 0.5):

  y_pred = model.predict(x)

  y_pred = np.where(y_pred > threshold, 1, 0)

  return y_pred



def display_loss_accuracy(history):

  accuracy = history.history["accuracy"]

  loss = history.history["loss"]

  val_accuracy = history.history["val_accuracy"]

  val_loss = history.history["val_loss"]

  epochs = range(1, len(accuracy) + 1)

  plt.figure(figsize=(16, 6))

  plt.subplot(1, 2, 1)

  plt.plot(epochs, accuracy, label="Training accuracy")

  plt.plot(epochs, val_accuracy, label="Validation accuracy")

  plt.title("Training and Validation accuracy")

  plt.legend()

  plt.subplot(1, 2, 2)

  plt.plot(epochs, loss, label="Training loss")

  plt.plot(epochs, val_loss, label="Validation loss")

  plt.title("Training and Validation loss")

  plt.legend()

  plt.title("Training and Validation loss")

  plt.figure()

  plt.show()



def display_accuracy( x , y, title =['train', 'val', 'test'] ):

  #test_model = keras.models.load_model(model_path)

  for xi, yi, titlei in zip(x, y, title):

    acc = accuracy_score(xi,yi)

    print(f"{titlei} accuracy: {acc:.2f}")



'''  train_loss, train_acc = test_model.evaluate(x_train,y_train)

  val_loss, val_acc = test_model.evaluate(x_val,y_val)

  test_loss, test_acc = test_model.evaluate(x_test, y_test)

  print(f"Train accuracy: {train_acc:.3f}")

  print(f"Val accuracy  : {val_acc:.3f}")

  print(f"Test accuracy : {test_acc:.3f}")'''





def display_confusion_matrix( x, y, title =['train', 'val', 'test']):

  #test_model = keras.models.load_model(model_path)

  plt.figure(figsize=(16, 4))

  plt.subplot(1, 3, 1)

# y_pred = test_model.predict(x[0])

#  y_pred = np.where(y_pred > 0.5, 1, 0)'''

  cm = confusion_matrix(x[0], y[0])

  sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)

  plt.title(title[0])

  plt.xlabel('Predicted')

  plt.ylabel('Actual')

  plt.title(title[0])

  plt.subplot(1, 3, 2)

#  y_pred = test_model.predict(x[1])

#  y_pred = np.where(y_pred > 0.5, 1, 0)'''

  cm = confusion_matrix(x[1], y[1])

  sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)

  plt.title(title[1])

  plt.xlabel('Predicted')

  plt.ylabel('Actual')

  plt.title(title[1])

  plt.subplot(1, 3, 3)

#  y_pred = test_model.predict(x[2])

#  y_pred = np.where(y_pred > 0.5, 1, 0)'''

  cm = confusion_matrix(x[2],y[2])

  sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)

  plt.title(title[2])

  plt.xlabel('Predicted')

  plt.ylabel('Actual')

  plt.title(title[2])

  plt.show()



def display_classification_report( x, y, title =['train', 'val', 'test']):

  #test_model = keras.models.load_model(model_path)

  class_names = ['normal', 'abnormal']

  for xi, yi, titlei in zip(x, y, title):

#   y_pred = test_model.predict(xi)

#   y_pred = np.where(y_pred > 0.5, 1, 0)

    print(f"Classification Report for {titlei}:")

    print(classification_report(xi, yi, target_names=class_names))



def display_f1_score(test_model, x, y, title):

  #test_model = keras.models.load_model(model_path)

  for xi, yi, titlei in zip(x, y, title):

    y_pred = test_model.predict(xi)

    y_pred = np.where(y_pred > 0.5, 1, 0)

    f1 = f1_score(yi, y_pred)

    print(f"{titlei} F1 Score: {f1:.3f}")



def display_roc_curve(x, y, title =['train', 'val', 'test']):

  #test_model = keras.models.load_model(model_path)

  plt.figure(figsize=(16, 4))

  plt.subplot(1, 3, 1)

#  y_pred = test_model.predict(x[0])

  fpr, tpr, thresholds = roc_curve(x[0],y[0])

  plt.plot(fpr, tpr, color='darkorange', lw=2, label='ROC curve (area = %0.2f)' % auc(fpr, tpr))

  plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')

  plt.xlim([0.0, 1.0])

  plt.ylim([0.0, 1.05])

  plt.xlabel('False Positive Rate')

  plt.ylabel('True Positive Rate')

  plt.title(f'{title[0]} Receiver Operating Characteristic')

  plt.legend(loc="lower right")

  plt.subplot(1, 3, 2)

#  y_pred = test_model.predict(x[1])

  fpr, tpr, thresholds = roc_curve(x[1],y[1])

  plt.plot(fpr, tpr, color='darkorange', lw=2, label='ROC curve (area = %0.2f)' % auc(fpr, tpr))

  plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')

  plt.xlim([0.0, 1.0])

  plt.ylim([0.0, 1.05])

  plt.xlabel('False Positive Rate')

  plt.ylabel('True Positive Rate')

  plt.title(f'{title[1]} Receiver Operating Characteristic')

  plt.legend(loc="lower right")

  plt.subplot(1, 3, 3)

#  y_pred = test_model.predict(x[2])

  fpr, tpr, thresholds = roc_curve(x[2],y[2])

  plt.plot(fpr, tpr, color='darkorange', lw=2, label='ROC curve (area = %0.2f)' % auc(fpr, tpr))

  plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')

  plt.xlim([0.0, 1.0])

  plt.ylim([0.0, 1.05])

  plt.xlabel('False Positive Rate')

  plt.ylabel('True Positive Rate')

  plt.title(f'{title[2]} Receiver Operating Characteristic')

  plt.legend(loc="lower right")

  plt.show()



def display_recall_precision(x, y, title =['train', 'val', 'test']):

  for xi, yi, titlei in zip(x, y, title):

    recall = recall_score(xi,yi)

    precision = precision_score(xi,yi)

    print(f"{titlei} Recall: {recall:.3f}")

    print(f"{titlei} Precision: {precision:.3f}")
model_1 = create_cnn_model(input_shape=(137, 310, 1))

model_1.compile(optimizer=Adam(learning_rate=0.001), loss='binary_crossentropy', metrics=['accuracy'])
plot_model(model_1, show_shapes=True, show_layer_names=True,to_file=input_path_model+'/model_1.png')



img = mpimg.imread(input_path_model+'/model_1.png')

plt.figure(figsize=(10, 12))  # Resize the figure

plt.imshow(img)

plt.axis('off')

plt.show()
model_1.summary()
# Construct the full path to the model file

model_path = os.path.join(input_path_model, "CNN_Model_1_0.keras")



checkpoint =  keras.callbacks.ModelCheckpoint(

              filepath=model_path,

              save_best_only=True,

              verbose=1,

              mode='min',

              monitor="val_loss")



lr_scheduler = keras.callbacks.ReduceLROnPlateau(

    monitor='val_loss',

    factor=0.1,

    patience=5,

    verbose=1)

early_stopping = keras.callbacks.EarlyStopping(

    monitor='val_loss',

    patience=5,

    verbose=1,

    restore_best_weights=True)



# Train the model

history = model_1.fit(x_train, y_train, epochs=40, batch_size=64, validation_data=(x_val, y_val), callbacks=[checkpoint,lr_scheduler], verbose=1)
display_loss_accuracy(history)
test_model = keras.models.load_model(model_path)
[y_train_pred, y_val_pred, y_test_pred]  = predict_value(test_model, [x_train, x_val, x_test],threshold=0.5)
display_accuracy([y_train, y_val, y_test], [y_train_pred, y_val_pred, y_test_pred], ['Train', 'Validation', 'Test'])
display_confusion_matrix([y_train, y_val, y_test], [y_train_pred, y_val_pred, y_test_pred], ['Train', 'Validation', 'Test'])
display_roc_curve( [y_train_pred, y_val_pred, y_test_pred], [y_train, y_val, y_test], ['Train', 'Validation', 'Test'])
display_classification_report([y_train_pred, y_val_pred, y_test_pred], [y_train, y_val, y_test], ['Train', 'Validation', 'Test'])
# Construct the full path to the model file

model_path = os.path.join(input_path_model, "CNN_Model_1_1.keras")



checkpoint =  keras.callbacks.ModelCheckpoint(

              filepath=model_path,

              save_best_only=True,

              verbose=1,

              mode='min',

              monitor="val_loss")



lr_scheduler = keras.callbacks.ReduceLROnPlateau(

    monitor='val_loss',

    factor=0.1,

    patience=5,

    verbose=1)

early_stopping = keras.callbacks.EarlyStopping(

    monitor='val_loss',

    patience=5,

    verbose=1,

    restore_best_weights=True)



# Train the model

history = model_1.fit(x_train, y_train, epochs=40, batch_size=64, validation_data=(x_val, y_val),  class_weight=class_weight_dict,

                      callbacks=[checkpoint,lr_scheduler], verbose=1)
display_loss_accuracy(history)
[y_train_pred, y_val_pred, y_test_pred]  = predict_value(test_model, [x_train, x_val, x_test],threshold=0.5)
display_accuracy([y_train, y_val, y_test], [y_train_pred, y_val_pred, y_test_pred], ['Train', 'Validation', 'Test'])
display_confusion_matrix([y_train, y_val, y_test], [y_train_pred, y_val_pred, y_test_pred], ['Train', 'Validation', 'Test'])
display_roc_curve( [y_train_pred, y_val_pred, y_test_pred], [y_train, y_val, y_test], ['Train', 'Validation', 'Test'])
display_classification_report([y_train_pred, y_val_pred, y_test_pred], [y_train, y_val, y_test], ['Train', 'Validation', 'Test'])
model_4 = build_model_4(input_shape=(137, 310, 1))

model_4.compile(optimizer=Adam(learning_rate=0.001), loss='binary_crossentropy', metrics=['accuracy'])
plot_model(model_4, show_shapes=True, show_layer_names=True,to_file=input_path_model+'/model_4.png')



img = mpimg.imread(input_path_model+'/model_4.png')

plt.figure(figsize=(10, 12))  # Resize the figure

plt.imshow(img)

plt.axis('off')

plt.show()
model_4.summary()
# Compute class weights

class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)

class_weight_dict = dict(zip(np.unique(y_train), class_weights))


class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
print(class_weight_dict)
# Construct the full path to the model file

model_path = os.path.join(input_path_model, "CNN_Model_4_0.keras")



checkpoint =  keras.callbacks.ModelCheckpoint(

              filepath=model_path,

              save_best_only=True,

              verbose=1,

              mode='min',

              monitor="val_loss")



lr_scheduler = keras.callbacks.ReduceLROnPlateau(

    monitor='val_loss',

    factor=0.1,

    patience=5,

    verbose=1)

early_stopping = keras.callbacks.EarlyStopping(

    monitor='val_loss',

    patience=5,

    verbose=1,

    restore_best_weights=True)



# Train the model

history = model_4.fit(x_train, y_train, epochs=50, batch_size=32, validation_data=(x_val, y_val),   class_weight=class_weight_dict, callbacks=[checkpoint], verbose=1)
test_model = keras.models.load_model(model_path)
display_loss_accuracy(history)
display_accuracy(test_model)
display_confusion_matrix(test_model, [x_train, x_val, x_test], [y_train, y_val, y_test], ['Train', 'Validation', 'Test'])
display_f1_score(test_model, [x_train, x_val, x_test], [y_train, y_val, y_test], ['Train', 'Validation', 'Test'])
display_classification_report(test_model, [x_train, x_val, x_test], [y_train, y_val, y_test], ['Train', 'Validation', 'Test'])
display_roc_curve(test_model, [x_train, x_val, x_test], [y_train, y_val, y_test], ['Train', 'Validation', 'Test'])
display_recall_precision(model_path, [x_train, x_val, x_test], [y_train, y_val, y_test], ['Train', 'Validation', 'Test'])
model_6 = build_model_6(input_shape=(137, 310, 1))

model_6.compile(optimizer=Adam(learning_rate=0.001), loss='binary_crossentropy', metrics=['accuracy'])
plot_model(model_6, show_shapes=True, show_layer_names=True,to_file=input_path_model+'/model_6.png')



img = mpimg.imread(input_path_model+'/model_6.png')

plt.figure(figsize=(10, 12))  # Resize the figure

plt.imshow(img)

plt.axis('off')

plt.show()
model_6.summary()
# Construct the full path to the model file

model_path = os.path.join(input_path_model, "CNN_Model_6_0.keras")



checkpoint =  keras.callbacks.ModelCheckpoint(

              filepath=model_path,

              save_best_only=True,

              verbose=1,

              mode='min',

              monitor="val_loss")



lr_scheduler = keras.callbacks.ReduceLROnPlateau(

    monitor='val_loss',

    factor=0.1,

    patience=5,

    verbose=1)

early_stopping = keras.callbacks.EarlyStopping(

    monitor='val_loss',

    patience=5,

    verbose=1,

    restore_best_weights=True)



# Train the model

history = model_6.fit(x_train, y_train, epochs=50, batch_size=32, validation_data=(x_val, y_val),   class_weight=class_weight_dict, callbacks=[checkpoint], verbose=1)
test_model = keras.models.load_model(model_path)
display_loss_accuracy(history)
display_accuracy(test_model)
display_confusion_matrix(test_model, [x_train, x_val, x_test], [y_train, y_val, y_test], ['Train', 'Validation', 'Test'])
display_f1_score(test_model, [x_train, x_val, x_test], [y_train, y_val, y_test], ['Train', 'Validation', 'Test'])
display_classification_report(test_model, [x_train, x_val, x_test], [y_train, y_val, y_test], ['Train', 'Validation', 'Test'])
display_roc_curve(test_model, [x_train, x_val, x_test], [y_train, y_val, y_test], ['Train', 'Validation', 'Test'])
display_recall_precision(model_path, [x_train, x_val, x_test], [y_train, y_val, y_test], ['Train', 'Validation', 'Test'])
model_5 = build_model_5(input_shape=(137, 310, 1))

model_5.compile(optimizer=Adam(learning_rate=0.001), loss='binary_crossentropy', metrics=['accuracy'])
plot_model(model_5, show_shapes=True, show_layer_names=True,to_file=input_path_model+'/model_5.png')



img = mpimg.imread(input_path_model+'/model_5.png')

plt.figure(figsize=(10, 12))  # Resize the figure

plt.imshow(img)

plt.axis('off')

plt.show()
model_5.summary()
# Construct the full path to the model file

model_path = os.path.join(input_path_model, "CNN_Model_5_0.keras")



checkpoint =  keras.callbacks.ModelCheckpoint(

              filepath=model_path,

              save_best_only=True,

              verbose=1,

              mode='min',

              monitor="val_loss")



lr_scheduler = keras.callbacks.ReduceLROnPlateau(

    monitor='val_loss',

    factor=0.1,

    patience=5,

    verbose=1)

early_stopping = keras.callbacks.EarlyStopping(

    monitor='val_loss',

    patience=5,

    verbose=1,

    restore_best_weights=True)



# Train the model

history = model_5.fit(x_train, y_train, epochs=50, batch_size=32, validation_data=(x_val, y_val),   class_weight=class_weight_dict,

                      callbacks=[checkpoint], verbose=1)
display_loss_accuracy(history)
test_model = keras.models.load_model(model_path)
display_accuracy(test_model)
display_confusion_matrix(test_model, [x_train, x_val, x_test], [y_train, y_val, y_test], ['Train', 'Validation', 'Test'])
display_loss_accuracy(history)
display_accuracy(model_path)
display_accuracy(model_path)
display_confusion_matrix(model_path, [x_train, x_val, x_test], [y_train, y_val, y_test], ['Train', 'Validation', 'Test'])
model_4.predict(x_val[1])
plt.imshow(x_val[1])  # x_val[1] is the second image in the validation set

plt.show()
plt.imshow(x_val[1110])  # x_val[1] is the second image in the validation set

plt.show()
y_val[1110]
y_val[19]

import json

# --- Export Metrics Function for App Integration ---
def export_metrics(model, x_test, y_test, x_train, y_train, x_val, y_val, output_path="model_metrics.json"):
    print("Computing metrics for export...")
    
    # Helper to calculate metrics for a dataset
    def get_metrics_dict(x, y):
        # Predict
        y_pred_prob = model.predict(x)
        y_pred = np.where(y_pred_prob > 0.5, 1, 0).flatten()
        y_true = y.flatten()
        
        # Calculate
        acc = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred, zero_division=0)
        rec = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        cm = confusion_matrix(y_true, y_pred).tolist()
        
        return {
            "Accuracy": float(acc),
            "Precision": float(prec),
            "Recall": float(rec),
            "F1 Score": float(f1),
            "Confusion Matrix": cm
        }

    # Gather all metrics
    metrics = {
        "Test": get_metrics_dict(x_test, y_test),
        "Train": get_metrics_dict(x_train, y_train),
        "Validation": get_metrics_dict(x_val, y_val)
    }

    # Save to JSON locally
    with open(output_path, 'w') as f:
        json.dump(metrics, f, indent=4)
    print(f"Metrics exported successfully to {output_path}")
    
    # Try saving to Google Drive as well
    try:
        drive_path = "/content/drive/MyDrive/Intro to Deep Learning/Final Project/model_metrics.json"
        # Ensure dir exists or just try save
        with open(drive_path, 'w') as f:
            json.dump(metrics, f, indent=4)
        print(f"Metrics also saved to Google Drive: {drive_path}")
    except Exception as e:
        print(f"Could not save to Drive: {e}")

# Automatically call this function if we are running in the script context
# Check for 'test_model' (loaded model) or 'model_1' (trained model)
if 'test_model' in locals():
    print("Using loaded 'test_model' for metrics export.")
    export_metrics(test_model, x_test, y_test, x_train, y_train, x_val, y_val)
elif 'model_1' in locals():
    print("Using trained 'model_1' for metrics export.")
    export_metrics(model_1, x_test, y_test, x_train, y_train, x_val, y_val)
else:
    print("No model found in scope. Metrics export skipped.")

