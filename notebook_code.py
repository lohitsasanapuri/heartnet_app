

# aws s3 sync --no-sign-request s3://physionet-open/challenge-2016/1.0.0/ DESTINATION

!pip install awscli



# Replace DESTINATION with the desired local path to store the downloaded files

!aws s3 sync --no-sign-request s3://physionet-open/challenge-2016/1.0.0/ /content/physionet_data
from google.colab import drive

drive.mount('/content/drive')
import os

import gc

import numpy as np

import pandas as pd

from scipy.io import wavfile

from scipy.signal import butter, filtfilt, spectrogram, stft

import matplotlib.pyplot as plt

import librosa

import librosa.display

import math

from PIL import Image

from scipy import signal

from tqdm import tqdm
output_directory_train = '/content/drive/MyDrive/Intro to Deep Learning/Final Project/Processed Data/Train Data/'

output_directory_test  = '/content/drive/MyDrive/Intro to Deep Learning/Final Project/Processed Data/Test Data/'
input_directory = '/content/physionet_data'

input_folders = ['training-a','training-b','training-c','training-d','training-e','training-f','validation']
df = pd.DataFrame(columns=['file_name','label','file_path'])

for folder in input_folders[0:6]:

  print(folder)

  df1 = pd.read_csv(os.path.join(input_directory,folder,'RECORDS-abnormal'), encoding='ascii',names=['file_name'])

  df1['label'] = 'abnormal'

  df1['file_path'] = os.path.join(input_directory,folder)

  print('Abnormal records : ', df1.shape[0])

  df = pd.concat([df, df1])

  df2 = pd.read_csv(os.path.join(input_directory,folder,'RECORDS-normal'), encoding='ascii',names=['file_name'])

  df2['label'] = 'normal'

  df2['file_path'] = os.path.join(input_directory,folder)

  df = pd.concat([df, df2])

  print('normal records   : ', df2.shape[0])



print(50*'*')

print('Total Abnormal records    : ', df[df['label']== 'abnormal'].shape[0])

print('Total Normal records      : ', df[df['label']== 'normal'].shape[0])

#print('Total records             : ', df.shape[0])

df_train = df.sort_values(by='file_name')

df_train.head()
#df.to_csv(os.path.join(output_directory_train,'REFERENCE.csv'))

os.makedirs(output_directory_train, exist_ok=True)

df_train.to_csv(os.path.join(output_directory_train, 'REFERENCE.csv'), index=False)
df_test = pd.read_csv(os.path.join(input_directory,input_folders[-1]+'/REFERENCE.csv'),names=['file_name','label'])

df_test['file_path'] = os.path.join(input_directory,input_folders[-1])

df_test.head()
os.makedirs(output_directory_test, exist_ok=True)

df_test.to_csv(os.path.join(output_directory_test,'REFERENCE.csv'))
def band_pass_filter(signal, sample_rate, low_freq, high_freq):

    nyquist = 0.5 * sample_rate

    low = low_freq / nyquist

    high = high_freq / nyquist

    b, a = butter(4, [low, high], btype='band')

    return filtfilt(b, a, signal)
df_output_train = pd.DataFrame(columns=['file_name','Image_name','label','file_output_path','is_paratial'])

for row in tqdm(df_train[3000:].iterrows()):

  #print(row[1]['file_path']+row[1]['file_name']+'.wav')



  signal_data, sr = librosa.load(row[1]['file_path']+'/'+row[1]['file_name']+'.wav', sr=None)  # Load the audio with its original sample rate

  if sr != 2000:

    signal_data = librosa.resample(signal_data, orig_sr=sr, target_sr=2000)

    sr = 2000



  target_length=16000



  for i in range(math.ceil(len(signal_data)/target_length)):



    signal = signal_data[i*target_length:(i+1)*target_length]

    #print(signal.shape)



    if len(signal) < window_size:

      signal = np.pad(signal, (0, window_size - len(signal)), mode='constant')



    filtered_signal = band_pass_filter(signal, sr, 20, 400)



    # Segment the filtered signal into 8-second windows (16000 samples)

    window_duration = 8

    window_size = window_duration * sr





    # Zero-pad or truncate the signal to 8 seconds

    if len(filtered_signal) < window_size:

      filtered_signal = np.pad(filtered_signal, (0, window_size - len(filtered_signal)), mode='constant')



      new_row = pd.DataFrame({'file_name': [row[1]['file_name']], 'Image_name': [row[1]['file_name']+'-'+str(i+1)],

                            'label':[row[1]['label']],'file_output_path':[output_directory_train+row[1]['file_name']+'-'+str(i+1)],

                            'is_paratial':[True]})



    else:

      filtered_signal = filtered_signal[:window_size]

      new_row = pd.DataFrame({'file_name': [row[1]['file_name']], 'Image_name': [row[1]['file_name']+'-'+str(i+1)],

                            'label':[row[1]['label']],'file_output_path':[output_directory_train+row[1]['file_name']+'-'+str(i+1)],

                            'is_paratial':[False]})



    # Set the parameters for STFT

    n_fft = 128  # FFT size of 128 points

    window_length = int(0.064 * sr)  # 64 ms window length in samples

    hop_length = window_length // 2  # 50% overlap (32 ms)



    # Use a Hamming window function

    window = np.hamming(window_length)



    # Compute the STFT

    S = librosa.stft(filtered_signal, n_fft=n_fft, hop_length=hop_length, win_length=window_length, window=window)



    # Convert the amplitude spectrogram to dB scale for better visualization

    S_db = librosa.amplitude_to_db(np.abs(S), ref=np.max)



    plt.figure(figsize=(12, 6))

    librosa.display.specshow(S_db, sr=sr, hop_length=hop_length, x_axis='time', y_axis='log', cmap='viridis')

    #plt.colorbar(format='%+2.0f dB')

    plt.axis('off')  # Hide axes for a cleaner image

    plt.margins(0)

    plt.gca().xaxis.set_major_locator(plt.NullLocator())  # Remove x-axis ticks

    plt.gca().yaxis.set_major_locator(plt.NullLocator())  # Remove y-axis ticks

    plt.savefig('spectrogram.png', bbox_inches='tight', pad_inches=0)



    image = Image.open('spectrogram.png')

    image = image.resize((310, 137), Image.Resampling.LANCZOS)  # Resize to 137 x 310 pixels

    image.save(output_directory_train+row[1]['file_name']+'-'+str(i+1)+'.png')

    plt.close()

    df_output_train = pd.concat([df_output_train, new_row], ignore_index=True)

    #print(df)

    #df_output_train = pd.concat([df_output_train, df])

    gc.collect()

df_output_train.to_csv(os.path.join(output_directory_train,'3000+_Prepocess_REFERENCE.csv'))
df_test.shape
df_output_test = pd.DataFrame(columns=['file_name','Image_name','label','file_output_path','is_paratial'])

for row in tqdm(df_test.iterrows()):

  #print(row[1]['file_path']+row[1]['file_name']+'.wav')



  signal_data, sr = librosa.load(row[1]['file_path']+'/'+row[1]['file_name']+'.wav', sr=None)  # Load the audio with its original sample rate

  if sr != 2000:

    signal_data = librosa.resample(signal_data, orig_sr=sr, target_sr=2000)

    sr = 2000



  target_length=16000



  for i in range(math.ceil(len(signal_data)/target_length)):



    signal = signal_data[i*target_length:(i+1)*target_length]

    #print(signal.shape)



    if len(signal) < window_size:

      signal = np.pad(signal, (0, window_size - len(signal)), mode='constant')



    filtered_signal = band_pass_filter(signal, sr, 20, 400)



    # Segment the filtered signal into 8-second windows (16000 samples)

    window_duration = 8

    window_size = window_duration * sr





    # Zero-pad or truncate the signal to 8 seconds

    if len(filtered_signal) < window_size:

      filtered_signal = np.pad(filtered_signal, (0, window_size - len(filtered_signal)), mode='constant')



      new_row = pd.DataFrame({'file_name': [row[1]['file_name']], 'Image_name': [row[1]['file_name']+'-'+str(i+1)],

                            'label':[row[1]['label']],'file_output_path':[output_directory_test+row[1]['file_name']+'-'+str(i+1)],

                            'is_paratial':[True]})



    else:

      filtered_signal = filtered_signal[:window_size]

      new_row = pd.DataFrame({'file_name': [row[1]['file_name']], 'Image_name': [row[1]['file_name']+'-'+str(i+1)],

                            'label':[row[1]['label']],'file_output_path':[output_directory_test+row[1]['file_name']+'-'+str(i+1)],

                            'is_paratial':[False]})



    # Set the parameters for STFT

    n_fft = 128  # FFT size of 128 points

    window_length = int(0.064 * sr)  # 64 ms window length in samples

    hop_length = window_length // 2  # 50% overlap (32 ms)



    # Use a Hamming window function

    window = np.hamming(window_length)



    # Compute the STFT

    S = librosa.stft(filtered_signal, n_fft=n_fft, hop_length=hop_length, win_length=window_length, window=window)



    # Convert the amplitude spectrogram to dB scale for better visualization

    S_db = librosa.amplitude_to_db(np.abs(S), ref=np.max)



    plt.figure(figsize=(12, 6))

    librosa.display.specshow(S_db, sr=sr, hop_length=hop_length, x_axis='time', y_axis='log', cmap='viridis')

    #plt.colorbar(format='%+2.0f dB')

    plt.axis('off')  # Hide axes for a cleaner image

    plt.margins(0)

    plt.gca().xaxis.set_major_locator(plt.NullLocator())  # Remove x-axis ticks

    plt.gca().yaxis.set_major_locator(plt.NullLocator())  # Remove y-axis ticks

    plt.savefig('spectrogram.png', bbox_inches='tight', pad_inches=0)



    image = Image.open('spectrogram.png')

    image = image.resize((310, 137), Image.Resampling.LANCZOS)  # Resize to 137 x 310 pixels

    image.save(output_directory_test+row[1]['file_name']+'-'+str(i+1)+'.png')

    plt.close()

    df_output_test = pd.concat([df_output_test, new_row], ignore_index=True)

    #print(df)

    #df_output_train = pd.concat([df_output_train, df])

    gc.collect()

df_output_test.to_csv(os.path.join(output_directory_test,'3000+_Prepocess_REFERENCE.csv'))
import glob

def get_csv_files(folder_path):

    """Scans a folder and returns a list of CSV file paths."""



    csv_files = glob.glob(f"{folder_path}/*.csv")

    return csv_files
get_csv_files(output_directory_train)
file_list = ['500_Prepocess_REFERENCE.csv','1000_Prepocess_REFERENCE.csv','1500_Prepocess_REFERENCE.csv',

             '2000_Prepocess_REFERENCE.csv','2500_Prepocess_REFERENCE.csv','3000_Prepocess_REFERENCE.csv','3000+_Prepocess_REFERENCE.csv']

df_train_preprocessed = pd.DataFrame(columns=['file_name','Image_name','label','file_output_path','is_paratial'])

for file in file_list:

  df_output = pd.read_csv(os.path.join(output_directory_train,file))

  df_train_preprocessed = pd.concat([df_train_preprocessed, df_output], ignore_index=True)
df_train_preprocessed.drop(columns=['Unnamed: 0'],inplace=True)
print(" Shape before duplicates : ",df_train_preprocessed.shape)

df_train_preprocessed.drop_duplicates(inplace=True)

print(" Shape After duplicates c: ",df_train_preprocessed.shape)
df_train_preprocessed.to_csv(os.path.join(output_directory_train,'train_preprocessed.csv'))
get_csv_files(output_directory_test)
df_test_preprocessed = pd.read_csv(os.path.join(output_directory_test,'3000+_Prepocess_REFERENCE.csv'))
df_test_preprocessed.drop(columns=['Unnamed: 0'],inplace=True)
df_test_preprocessed.to_csv(os.path.join(output_directory_test,'test_preprocessed.csv'))
exit
audio_path = '/content/physionet_data/training-a/a0007.wav'

signal_data, sr = librosa.load(audio_path, sr=None)  # Load the audio with its original sample rate

if sr != 2000:

    signal_data = librosa.resample(signal_data, orig_sr=sr, target_sr=2000)

    sr = 2000

#signal_data = signal_data[:16000]

#print(sr)

#print(signal_data.shape)

target_length=16000

for i in range(math.ceil(len(signal_data)/target_length)):

  #print(i)

  signal = signal_data[i*target_length:(i+1)*target_length]

  print([i*target_length,(i+1)*target_length])

  #plt.plot(signal)

  #plt.show()

  filtered_signal = band_pass_filter(signal, sr, 20, 400)

  #plt.plot(filtered_signal)

  #plt.show()

  # Segment the filtered signal into 8-second windows (16000 samples)

  window_duration = 8

  window_size = window_duration * sr



  # Zero-pad or truncate the signal to 8 seconds

  if len(filtered_signal) < window_size:

    filtered_signal = np.pad(filtered_signal, (0, window_size - len(filtered_signal)), mode='constant')

  else:

    filtered_signal = filtered_signal[:window_size]



 # Set the parameters for STFT

  n_fft = 128  # FFT size of 128 points

  window_length = int(0.064 * sr)  # 64 ms window length in samples

  hop_length = window_length // 2  # 50% overlap (32 ms)



  # Use a Hamming window function

  window = np.hamming(window_length)



  # Compute the STFT

  S = librosa.stft(filtered_signal, n_fft=n_fft, hop_length=hop_length, win_length=window_length, window=window)



  # Convert the amplitude spectrogram to dB scale for better visualization

  S_db = librosa.amplitude_to_db(np.abs(S), ref=np.max)





  # Plot the spectrogram

  plt.figure(figsize=(12, 6))

  librosa.display.specshow(S_db, sr=sr, hop_length=hop_length, x_axis='time', y_axis='log', cmap='viridis')

  plt.colorbar(format='%+2.0f dB')

  #plt.savefig('spectrogram - '+str(i)+'.png', bbox_inches='tight', pad_inches=0)

  plt.title('STFT-based Spectrogram with Hamming Window')

  plt.xlabel('Time (s)')

  plt.ylabel('Frequency (Hz)')

  plt.tight_layout()

  plt.show()



  plt.figure(figsize=(12, 6))

  librosa.display.specshow(S_db, sr=sr, hop_length=hop_length, x_axis='time', y_axis='log', cmap='viridis')

  #plt.colorbar(format='%+2.0f dB')

  plt.axis('off')  # Hide axes for a cleaner image

  plt.margins(0)

  plt.gca().xaxis.set_major_locator(plt.NullLocator())  # Remove x-axis ticks

  plt.gca().yaxis.set_major_locator(plt.NullLocator())  # Remove y-axis ticks

  plt.savefig('spectrogram - '+str(i)+'.png', bbox_inches='tight', pad_inches=0)



  image = Image.open('spectrogram - '+str(i)+'.png')

  image = image.resize((310, 137), Image.Resampling.LANCZOS)  # Resize to 137 x 310 pixels

  image.save('spectrogram - '+str(i)+'Clean.png')

'''

  # Save the spectrogram as an image

  plt.savefig('spectrogram.png', bbox_inches='tight', pad_inches=0)

  plt.close()



  # Resize the spectrogram image to 137 x 310

  image = Image.open('spectrogram - '+str(i)+'.png')

  image = image.resize((137, 310), Image.Resampling.LANCZOS)  # Resize to 137 x 310 pixels

  image.save('spectrogram_137x310.png')



  #print("Spectrogram saved as 'spectrogram_137x310.png'")

'''

# aws s3 sync --no-sign-request s3://physionet-open/challenge-2016/1.0.0/ DESTINATION

!pip install awscli



# Replace DESTINATION with the desired local path to store the downloaded files

!aws s3 sync --no-sign-request s3://physionet-open/challenge-2016/1.0.0/ /content/physionet_data



output_directory_train = '/content/drive/MyDrive/Intro to Deep Learning/Final Project/Processed Data/Train Data/'

output_directory_test  = '/content/drive/MyDrive/Intro to Deep Learning/Final Project/Processed Data/Test Data/'



input_directory = '/content/physionet_data'

input_folders = ['training-a','training-b','training-c','training-d','training-e','training-f','validation']



df = pd.DataFrame(columns=['file_name','label','file_path'])

for folder in input_folders[0:6]:

  print(folder)

  df1 = pd.read_csv(os.path.join(input_directory,folder,'RECORDS-abnormal'), encoding='ascii',names=['file_name'])

  df1['label'] = 'abnormal'

  df1['file_path'] = os.path.join(input_directory,folder)

  print('Abnormal records : ', df1.shape[0])

  df = pd.concat([df, df1])

  df2 = pd.read_csv(os.path.join(input_directory,folder,'RECORDS-normal'), encoding='ascii',names=['file_name'])

  df2['label'] = 'normal'

  df2['file_path'] = os.path.join(input_directory,folder)

  df = pd.concat([df, df2])

  print('normal records   : ', df2.shape[0])



print(50*'*')

print('Total Abnormal records    : ', df[df['label']== 'abnormal'].shape[0])

print('Total Normal records      : ', df[df['label']== 'normal'].shape[0])

#print('Total records             : ', df.shape[0])



#df.to_csv(os.path.join(output_directory_train,'REFERENCE.csv'))

os.makedirs(output_directory_train, exist_ok=True)

df_train.to_csv(os.path.join(output_directory_train, 'REFERENCE.csv'), index=False)



df_test = pd.read_csv(os.path.join(input_directory,input_folders[-1]+'/REFERENCE.csv'),names=['file_name','label'])

df_test['file_path'] = os.path.join(input_directory,input_folders[-1])

df_test.head()



def band_pass_filter(signal, sample_rate, low_freq, high_freq):

    nyquist = 0.5 * sample_rate

    low = low_freq / nyquist

    high = high_freq / nyquist

    b, a = butter(4, [low, high], btype='band')

    return filtfilt(b, a, signal)



df_output_train = pd.DataFrame(columns=['file_name','Image_name','label','file_output_path','is_paratial'])

for row in tqdm(df_train[3000:].iterrows()):

  #print(row[1]['file_path']+row[1]['file_name']+'.wav')



  signal_data, sr = librosa.load(row[1]['file_path']+'/'+row[1]['file_name']+'.wav', sr=None)  # Load the audio with its original sample rate

  if sr != 2000:

    signal_data = librosa.resample(signal_data, orig_sr=sr, target_sr=2000)

    sr = 2000



  target_length=16000



  for i in range(math.ceil(len(signal_data)/target_length)):



    signal = signal_data[i*target_length:(i+1)*target_length]

    #print(signal.shape)



    if len(signal) < window_size:

      signal = np.pad(signal, (0, window_size - len(signal)), mode='constant')



    filtered_signal = band_pass_filter(signal, sr, 20, 400)



    # Segment the filtered signal into 8-second windows (16000 samples)

    window_duration = 8

    window_size = window_duration * sr





    # Zero-pad or truncate the signal to 8 seconds

    if len(filtered_signal) < window_size:

      filtered_signal = np.pad(filtered_signal, (0, window_size - len(filtered_signal)), mode='constant')



      new_row = pd.DataFrame({'file_name': [row[1]['file_name']], 'Image_name': [row[1]['file_name']+'-'+str(i+1)],

                            'label':[row[1]['label']],'file_output_path':[output_directory_train+row[1]['file_name']+'-'+str(i+1)],

                            'is_paratial':[True]})



    else:

      filtered_signal = filtered_signal[:window_size]

      new_row = pd.DataFrame({'file_name': [row[1]['file_name']], 'Image_name': [row[1]['file_name']+'-'+str(i+1)],

                            'label':[row[1]['label']],'file_output_path':[output_directory_train+row[1]['file_name']+'-'+str(i+1)],

                            'is_paratial':[False]})



    # Set the parameters for STFT

    n_fft = 128  # FFT size of 128 points

    window_length = int(0.064 * sr)  # 64 ms window length in samples

    hop_length = window_length // 2  # 50% overlap (32 ms)



    # Use a Hamming window function

    window = np.hamming(window_length)



    # Compute the STFT

    S = librosa.stft(filtered_signal, n_fft=n_fft, hop_length=hop_length, win_length=window_length, window=window)



    # Convert the amplitude spectrogram to dB scale for better visualization

    S_db = librosa.amplitude_to_db(np.abs(S), ref=np.max)



    plt.figure(figsize=(12, 6))

    librosa.display.specshow(S_db, sr=sr, hop_length=hop_length, x_axis='time', y_axis='log', cmap='viridis')

    #plt.colorbar(format='%+2.0f dB')

    plt.axis('off')  # Hide axes for a cleaner image

    plt.margins(0)

    plt.gca().xaxis.set_major_locator(plt.NullLocator())  # Remove x-axis ticks

    plt.gca().yaxis.set_major_locator(plt.NullLocator())  # Remove y-axis ticks

    plt.savefig('spectrogram.png', bbox_inches='tight', pad_inches=0)



    image = Image.open('spectrogram.png')

    image = image.resize((310, 137), Image.Resampling.LANCZOS)  # Resize to 137 x 310 pixels

    image.save(output_directory_train+row[1]['file_name']+'-'+str(i+1)+'.png')

    plt.close()

    df_output_train = pd.concat([df_output_train, new_row], ignore_index=True)

    #print(df)

    #df_output_train = pd.concat([df_output_train, df])

    gc.collect()

df_output_train.to_csv(os.path.join(output_directory_train,'3000+_Prepocess_REFERENCE.csv'))





df_output_test = pd.DataFrame(columns=['file_name','Image_name','label','file_output_path','is_paratial'])

for row in tqdm(df_test.iterrows()):

  #print(row[1]['file_path']+row[1]['file_name']+'.wav')



  signal_data, sr = librosa.load(row[1]['file_path']+'/'+row[1]['file_name']+'.wav', sr=None)  # Load the audio with its original sample rate

  if sr != 2000:

    signal_data = librosa.resample(signal_data, orig_sr=sr, target_sr=2000)

    sr = 2000



  target_length=16000



  for i in range(math.ceil(len(signal_data)/target_length)):



    signal = signal_data[i*target_length:(i+1)*target_length]

    #print(signal.shape)



    if len(signal) < window_size:

      signal = np.pad(signal, (0, window_size - len(signal)), mode='constant')



    filtered_signal = band_pass_filter(signal, sr, 20, 400)



    # Segment the filtered signal into 8-second windows (16000 samples)

    window_duration = 8

    window_size = window_duration * sr





    # Zero-pad or truncate the signal to 8 seconds

    if len(filtered_signal) < window_size:

      filtered_signal = np.pad(filtered_signal, (0, window_size - len(filtered_signal)), mode='constant')



      new_row = pd.DataFrame({'file_name': [row[1]['file_name']], 'Image_name': [row[1]['file_name']+'-'+str(i+1)],

                            'label':[row[1]['label']],'file_output_path':[output_directory_test+row[1]['file_name']+'-'+str(i+1)],

                            'is_paratial':[True]})



    else:

      filtered_signal = filtered_signal[:window_size]

      new_row = pd.DataFrame({'file_name': [row[1]['file_name']], 'Image_name': [row[1]['file_name']+'-'+str(i+1)],

                            'label':[row[1]['label']],'file_output_path':[output_directory_test+row[1]['file_name']+'-'+str(i+1)],

                            'is_paratial':[False]})



    # Set the parameters for STFT

    n_fft = 128  # FFT size of 128 points

    window_length = int(0.064 * sr)  # 64 ms window length in samples

    hop_length = window_length // 2  # 50% overlap (32 ms)



    # Use a Hamming window function

    window = np.hamming(window_length)



    # Compute the STFT

    S = librosa.stft(filtered_signal, n_fft=n_fft, hop_length=hop_length, win_length=window_length, window=window)



    # Convert the amplitude spectrogram to dB scale for better visualization

    S_db = librosa.amplitude_to_db(np.abs(S), ref=np.max)



    plt.figure(figsize=(12, 6))

    librosa.display.specshow(S_db, sr=sr, hop_length=hop_length, x_axis='time', y_axis='log', cmap='viridis')

    #plt.colorbar(format='%+2.0f dB')

    plt.axis('off')  # Hide axes for a cleaner image

    plt.margins(0)

    plt.gca().xaxis.set_major_locator(plt.NullLocator())  # Remove x-axis ticks

    plt.gca().yaxis.set_major_locator(plt.NullLocator())  # Remove y-axis ticks

    plt.savefig('spectrogram.png', bbox_inches='tight', pad_inches=0)



    image = Image.open('spectrogram.png')

    image = image.resize((310, 137), Image.Resampling.LANCZOS)  # Resize to 137 x 310 pixels

    image.save(output_directory_test+row[1]['file_name']+'-'+str(i+1)+'.png')

    plt.close()

    df_output_test = pd.concat([df_output_test, new_row], ignore_index=True)

    #print(df)

    #df_output_train = pd.concat([df_output_train, df])

    gc.collect()

df_output_test.to_csv(os.path.join(output_directory_test,'3000+_Prepocess_REFERENCE.csv'))



import glob

def get_csv_files(folder_path):

    """Scans a folder and returns a list of CSV file paths."""



    csv_files = glob.glob(f"{folder_path}/*.csv")

    return csv_files





file_list = ['500_Prepocess_REFERENCE.csv','1000_Prepocess_REFERENCE.csv','1500_Prepocess_REFERENCE.csv',

             '2000_Prepocess_REFERENCE.csv','2500_Prepocess_REFERENCE.csv','3000_Prepocess_REFERENCE.csv','3000+_Prepocess_REFERENCE.csv']

df_train_preprocessed = pd.DataFrame(columns=['file_name','Image_name','label','file_output_path','is_paratial'])

for file in file_list:

  df_output = pd.read_csv(os.path.join(output_directory_train,file))

  df_train_preprocessed = pd.concat([df_train_preprocessed, df_output], ignore_index=True)



df_train_preprocessed.drop(columns=['Unnamed: 0'],inplace=True)



print(" Shape before duplicates : ",df_train_preprocessed.shape)

df_train_preprocessed.drop_duplicates(inplace=True)

print(" Shape After duplicates c: ",df_train_preprocessed.shape)



df_train_preprocessed.to_csv(os.path.join(output_directory_train,'train_preprocessed.csv'))



get_csv_files(output_directory_test)



df_test_preprocessed = pd.read_csv(os.path.join(output_directory_test,'3000+_Prepocess_REFERENCE.csv'))

df_test_preprocessed.drop(columns=['Unnamed: 0'],inplace=True)



df_test_preprocessed.to_csv(os.path.join(output_directory_test,'test_preprocessed.csv'))





audio_path = '/content/physionet_data/training-a/a0007.wav'

signal_data, sr = librosa.load(audio_path, sr=None)  # Load the audio with its original sample rate

if sr != 2000:

    signal_data = librosa.resample(signal_data, orig_sr=sr, target_sr=2000)

    sr = 2000

#signal_data = signal_data[:16000]

#print(sr)

#print(signal_data.shape)

target_length=16000

for i in range(math.ceil(len(signal_data)/target_length)):

  #print(i)

  signal = signal_data[i*target_length:(i+1)*target_length]

  print([i*target_length,(i+1)*target_length])

  #plt.plot(signal)

  #plt.show()

  filtered_signal = band_pass_filter(signal, sr, 20, 400)

  #plt.plot(filtered_signal)

  #plt.show()

  # Segment the filtered signal into 8-second windows (16000 samples)

  window_duration = 8

  window_size = window_duration * sr



  # Zero-pad or truncate the signal to 8 seconds

  if len(filtered_signal) < window_size:

    filtered_signal = np.pad(filtered_signal, (0, window_size - len(filtered_signal)), mode='constant')

  else:

    filtered_signal = filtered_signal[:window_size]



 # Set the parameters for STFT

  n_fft = 128  # FFT size of 128 points

  window_length = int(0.064 * sr)  # 64 ms window length in samples

  hop_length = window_length // 2  # 50% overlap (32 ms)



  # Use a Hamming window function

  window = np.hamming(window_length)



  # Compute the STFT

  S = librosa.stft(filtered_signal, n_fft=n_fft, hop_length=hop_length, win_length=window_length, window=window)



  # Convert the amplitude spectrogram to dB scale for better visualization

  S_db = librosa.amplitude_to_db(np.abs(S), ref=np.max)





  # Plot the spectrogram

  plt.figure(figsize=(12, 6))

  librosa.display.specshow(S_db, sr=sr, hop_length=hop_length, x_axis='time', y_axis='log', cmap='viridis')

  plt.colorbar(format='%+2.0f dB')

  #plt.savefig('spectrogram - '+str(i)+'.png', bbox_inches='tight', pad_inches=0)

  plt.title('STFT-based Spectrogram with Hamming Window')

  plt.xlabel('Time (s)')

  plt.ylabel('Frequency (Hz)')

  plt.tight_layout()

  plt.show()



  plt.figure(figsize=(12, 6))

  librosa.display.specshow(S_db, sr=sr, hop_length=hop_length, x_axis='time', y_axis='log', cmap='viridis')

  #plt.colorbar(format='%+2.0f dB')

  plt.axis('off')  # Hide axes for a cleaner image

  plt.margins(0)

  plt.gca().xaxis.set_major_locator(plt.NullLocator())  # Remove x-axis ticks

  plt.gca().yaxis.set_major_locator(plt.NullLocator())  # Remove y-axis ticks

  plt.savefig('spectrogram - '+str(i)+'.png', bbox_inches='tight', pad_inches=0)



  image = Image.open('spectrogram - '+str(i)+'.png')

  image = image.resize((310, 137), Image.Resampling.LANCZOS)  # Resize to 137 x 310 pixels

  image.save('spectrogram - '+str(i)+'Clean.png')

'''

  # Save the spectrogram as an image

  plt.savefig('spectrogram.png', bbox_inches='tight', pad_inches=0)

  plt.close()



  # Resize the spectrogram image to 137 x 310

  image = Image.open('spectrogram - '+str(i)+'.png')

  image = image.resize((137, 310), Image.Resampling.LANCZOS)  # Resize to 137 x 310 pixels

  image.save('spectrogram_137x310.png')



  #print("Spectrogram saved as 'spectrogram_137x310.png'")

'''





# Load the audio data

audio_path = '/content/physionet_data/training-a/a0007.wav'

signal_data, sr = librosa.load(audio_path, sr=None)  # Load the audio with its original sample rate

signal_data = signal_data[:16000]

# print(sr)

# print(signal_data.shape)

# Resample to 2000 Hz if the original sample rate is different

if sr != 2000:

    signal_data = librosa.resample(signal_data, orig_sr=sr, target_sr=2000)

    sr = 2000



# Apply a 4th order Butterworth bandpass filter with cutoff frequencies of 20-400 Hz

nyquist = 0.5 * sr

low = 20 / nyquist

high = 400 / nyquist

b, a = signal.butter(4, [low, high], btype='bandpass')

filtered_signal = signal.filtfilt(b, a, signal_data)



# Segment the filtered signal into 8-second windows (16000 samples)

window_duration = 8

window_size = window_duration * sr



# Zero-pad or truncate the signal to 8 seconds

if len(filtered_signal) < window_size:

    filtered_signal = np.pad(filtered_signal, (0, window_size - len(filtered_signal)), mode='constant')

else:

    filtered_signal = filtered_signal[:window_size]



# Set the parameters for STFT

n_fft = 128  # FFT size of 128 points

window_length = int(0.064 * sr)  # 64 ms window length in samples

hop_length = window_length // 2  # 50% overlap (32 ms)



# Use a Hamming window function

window = np.hamming(window_length)



# Compute the STFT

S = librosa.stft(filtered_signal, n_fft=n_fft, hop_length=hop_length, win_length=window_length, window=window)



# Convert the amplitude spectrogram to dB scale for better visualization

S_db = librosa.amplitude_to_db(np.abs(S), ref=np.max)



# Plot the spectrogram

plt.figure(figsize=(12, 6))

librosa.display.specshow(S_db, sr=sr, hop_length=hop_length, x_axis='time', y_axis='log', cmap='viridis')

plt.colorbar(format='%+2.0f dB')

plt.title('STFT-based Spectrogram with Hamming Window')

plt.xlabel('Time (s)')

plt.ylabel('Frequency (Hz)')

plt.tight_layout()

plt.show()



def band_pass_filter(signal, sample_rate, low_freq, high_freq):

    nyquist = 0.5 * sample_rate

    low = low_freq / nyquist

    high = high_freq / nyquist

    b, a = butter(4, [low, high], btype='band')

    return filtfilt(b, a, signal)



sample_rate, signal = wavfile.read('/content/physionet_data/training-a/a0007.wav')

plt.plot(signal[:2000])

 # Apply band-pass filter

filtered_signal = band_pass_filter(signal, sample_rate, 20, 400)

plt.plot(filtered_signal[:2000])

plt.legend(['Original Signal', 'Filtered Signal'])

plt.show()

# Calculate window length in samples for 64 ms duration

window_length = int(0.064 * sample_rate)

# FFT length of 128 points

nfft = max(128, window_length)

f, t, Sxx = stft(signal, fs=sample_rate, window='hamming', nperseg=window_length, nfft=nfft)

plt.specgram(f, t, Sxx, NFFT=1024, Fs=sample_rate, noverlap=900)





def create_spectrogram(signal, sample_rate):

    # Calculate window length in samples for 64 ms duration

    window_length = int(0.064 * sample_rate)



    # FFT length of 128 points

    nfft = max(128, window_length)



    # Calculate overlap to achieve 310 time points

    # (assuming signal length is sufficient)

    noverlap = window_length - (len(signal) - window_length) // (310 - 1)



    f, t, Sxx = stft(signal, fs=sample_rate, window='hamming',

                     nperseg=window_length, noverlap=noverlap, nfft=nfft)



    # Trim or pad frequency axis to 137 points

    if len(f) > 137:

        f = f[:137]

        Sxx = Sxx[:137, :]

    elif len(f) < 137:

        f = np.pad(f, (0, 137 - len(f)), mode='constant')

        Sxx = np.pad(Sxx, ((0, 137 - Sxx.shape[0]), (0, 0)), mode='constant')



    return f, t, Sxx













def load_and_preprocess_pcg(file_path, target_length=16000):

    # Load PCG signal

    sample_rate, signal = wavfile.read(file_path)



    # Ensure signal is mono

    if len(signal.shape) > 1:

        signal = signal[:, 0]



    for i in range(math.ceil(len(signal)/target_length)):

      # print(i)

      # print([i*target_length,(i+1)*target_length])

      signal = signal[i*target_length:(i+1)*target_length]

      # Pad or truncate to 8 seconds (16000 samples)

      if len(signal) < target_length:

          signal = np.pad(signal, (0, target_length - len(signal)), 'constant')

      else:

          signal = signal[:target_length]

      # Apply band-pass filter

      filtered_signal = band_pass_filter(signal, sample_rate, 20, 400)

      #

      f, t, Sxx = create_spectrogram(filtered_signal, target_length)

      plot_spectrogram(f, t, Sxx, "Heart Sound Spectrogram")

    return



sample_rate, signal = wavfile.read('/content/physionet_data/training-a/a0006.wav')

signal = signal[:16000]

filtered_signal = band_pass_filter(signal, sample_rate, 20, 400)

f, t, Sxx = create_spectrogram(filtered_signal, sample_rate)



import numpy as np

import matplotlib.pyplot as plt

from scipy.io import wavfile



# Read the WAV file

def read_wav_file(file_path):

    sample_rate, data = wavfile.read(file_path)

    return sample_rate, data



# Create Hamming window

def hamming_window(window_length):

    n = np.arange(window_length)

    return 0.54 - 0.46 * np.cos(2 * np.pi * n / (window_length - 1))



# Compute STFT

def compute_stft(signal, window_length, hop_length, nfft):

    num_samples = len(signal)

    num_frames = 1 + (num_samples - window_length) // hop_length

    stft_matrix = np.zeros((nfft // 2 + 1, num_frames), dtype=complex)



    window = hamming_window(window_length)



    for i in range(num_frames):

        start = i * hop_length

        end = start + window_length

        frame = signal[start:end] * window

        spectrum = np.fft.rfft(frame, n=nfft)

        stft_matrix[:, i] = spectrum



    return stft_matrix



# Generate spectrogram

def generate_spectrogram(stft_matrix):

    return np.abs(stft_matrix)**2



# Main execution

if __name__ == "__main__":

    file_path = '/content/physionet_data/training-a/a0006.wav'

    sample_rate, signal = read_wav_file(file_path)



    # If stereo, take only one channel

    if len(signal.shape) > 1:

        signal = signal[:, 0]



    # Parameters

    window_length = int(0.064 * sample_rate)  # 64 ms window

    hop_length = window_length // 2  # 50% overlap

    nfft = 128  # FFT length



    # Compute STFT

    stft_matrix = compute_stft(signal, window_length, hop_length, nfft)



    # Generate spectrogram

    spectrogram = generate_spectrogram(stft_matrix)



    # Resize spectrogram to 137 x 310

    spectrogram_resized = np.zeros((137, 310))

    spectrogram_resized[:min(137, spectrogram.shape[0]), :min(310, spectrogram.shape[1])] = spectrogram[:137, :310]



    # Plot spectrogram

    plt.figure(figsize=(10, 6))

    #plt.imshow(10 * np.log10(spectrogram_resized + 1e-10), aspect='auto', origin='lower', cmap='jet')

    plt.imshow(10 * np.log10(spectrogram + 1e-10), aspect='auto', origin='lower', cmap='jet')

    plt.imshow(spectrogram, aspect='auto', origin='lower', cmap='jet')

    plt.title('Heart Sound Spectrogram')

    plt.ylabel('Frequency Bin')

    plt.xlabel('Time Frame')

    plt.colorbar(label='Power/Frequency (dB/Hz)')

    plt.show()



    print(f"Spectrogram shape: {spectrogram_resized.shape}")

def band_pass_filter(signal, sample_rate, low_freq, high_freq):

    nyquist = 0.5 * sample_rate

    low = low_freq / nyquist

    high = high_freq / nyquist

    b, a = butter(4, [low, high], btype='band')

    return filtfilt(b, a, signal)
sample_rate, signal = wavfile.read('/content/physionet_data/training-a/a0007.wav')

plt.plot(signal[:2000])

 # Apply band-pass filter

filtered_signal = band_pass_filter(signal, sample_rate, 20, 400)

plt.plot(filtered_signal[:2000])

plt.legend(['Original Signal', 'Filtered Signal'])

plt.show()

# Calculate window length in samples for 64 ms duration

window_length = int(0.064 * sample_rate)

# FFT length of 128 points

nfft = max(128, window_length)

f, t, Sxx = stft(signal, fs=sample_rate, window='hamming', nperseg=window_length, nfft=nfft)

plt.specgram(f, t, Sxx, NFFT=1024, Fs=sample_rate, noverlap=900)
target_length=16000

for i in range(math.ceil(len(signal)/target_length)):

  print(i)

  print([i*target_length,(i+1)*target_length])

  #plt.plot(signal[i*target_length:(i+1)*target_length])

  #plt.show()

def create_spectrogram(signal, sample_rate):

    # Calculate window length in samples for 64 ms duration

    window_length = int(0.064 * sample_rate)



    # FFT length of 128 points

    nfft = max(128, window_length)



    # Calculate overlap to achieve 310 time points

    # (assuming signal length is sufficient)

    noverlap = window_length - (len(signal) - window_length) // (310 - 1)



    f, t, Sxx = stft(signal, fs=sample_rate, window='hamming',

                     nperseg=window_length, noverlap=noverlap, nfft=nfft)



    # Trim or pad frequency axis to 137 points

    if len(f) > 137:

        f = f[:137]

        Sxx = Sxx[:137, :]

    elif len(f) < 137:

        f = np.pad(f, (0, 137 - len(f)), mode='constant')

        Sxx = np.pad(Sxx, ((0, 137 - Sxx.shape[0]), (0, 0)), mode='constant')



    return f, t, Sxx
def plot_spectrogram(f, t, Sxx, title):

    plt.figure(figsize=(10, 6))

    plt.plot(Sxx)

    #plt.pcolormesh(t, f, 10 * np.log10(np.abs(Sxx)), shading='gouraud')

    plt.ylabel('Frequency [Hz]')

    plt.xlabel('Time [sec]')

    plt.title(title)

    plt.colorbar(label='Magnitude [dB]')

    plt.show()
def load_and_preprocess_pcg(file_path, target_length=16000):

    # Load PCG signal

    sample_rate, signal = wavfile.read(file_path)



    # Ensure signal is mono

    if len(signal.shape) > 1:

        signal = signal[:, 0]



    for i in range(math.ceil(len(signal)/target_length)):

      # print(i)

      # print([i*target_length,(i+1)*target_length])

      signal = signal[i*target_length:(i+1)*target_length]

      # Pad or truncate to 8 seconds (16000 samples)

      if len(signal) < target_length:

          signal = np.pad(signal, (0, target_length - len(signal)), 'constant')

      else:

          signal = signal[:target_length]

      # Apply band-pass filter

      filtered_signal = band_pass_filter(signal, sample_rate, 20, 400)

      #

      f, t, Sxx = create_spectrogram(filtered_signal, target_length)

      plot_spectrogram(f, t, Sxx, "Heart Sound Spectrogram")

    return







load_and_preprocess_pcg('/content/physionet_data/training-a/a0006.wav')
for index, row in df_train.iterrows():

  print(os.path.join(row['file_path'],row['file_name']+'.wav'))
