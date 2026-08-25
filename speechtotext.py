# Step 2: Import necessary libraries
from ibm_watson import SpeechToTextV1
from ibm_cloud_sdk_core.authenticators import IAMAuthenticator
import os

# Step 3: Set up authentication and create the service instance
# IMPORTANT: Replace with your actual API key and URL
apikey = '_xWzIem-nrSGigM3BLWiQSDWnV8Xzr2KuZT-oVTAJOjH'
url = 'https://api.au-syd.speech-to-text.watson.cloud.ibm.com/instances/8d541cb2-7d22-43c1-be76-2b7a6809e9e2'

authenticator = IAMAuthenticator(apikey)
speech_to_text = SpeechToTextV1(authenticator=authenticator)
speech_to_text.set_service_url(url)

# Step 4: Upload audio file (WAV, MP3, FLAC recommended)
# This will open a file picker dialog for you to upload a local file
from google.colab import files
uploaded = files.upload()

# Get the filename of the uploaded file
filename = list(uploaded.keys())[0]

# Determine the content type based on file extension
file_extension = os.path.splitext(filename)[1].lower()
if file_extension == '.wav':
    content_type = 'audio/wav'
elif file_extension == '.mp3':
    content_type = 'audio/mp3'
elif file_extension == '.flac':
    content_type = 'audio/flac'
else:
    # Default to wav if extension is unknown, or handle other formats
    content_type = 'audio/wav'
    print(f"Warning: Unknown file extension '{file_extension}'. Assuming 'audio/wav'.")


# Step 5: Convert speech to text
with open(filename, 'rb') as audio_file:
    result = speech_to_text.recognize(
        audio=audio_file,
        content_type=content_type,
        model='en-US_BroadbandModel'
    ).get_result()

# Step 6: Print transcript
transcript = result['results'][0]['alternatives'][0]['transcript']
print("Transcription:")
print(transcript)