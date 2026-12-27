# Early Human Behavior Prediction Using Time-Varying Recurrent Neural Networks

Main Project (20MCA246) by PRAJIL P. Guide: Dr. Sangeetha Jose.

A Django web application that predicts a human behavior from only the **first few seconds** of a video, before the action is complete. It uses a Time-Varying Recurrent Neural Network (TV-RNN), which uses a different set of weights for each time window, and compares it with standard RNNs.

Based on: Y. Zhang, C. Mitelut, D. J. Arpin, D. Vaillancourt, T. Murphy and S. Saxena, "Behavioral Classification of Sequential Neural Activity Using Time Varying Recurrent Neural Networks," *IEEE Transactions on Neural Systems and Rehabilitation Engineering*, vol. 33, 2025, doi: 10.1109/TNSRE.2025.3586175.

## How it works

1. A video is uploaded, and frames are sampled at 5 frames per second (up to 30 frames, i.e. 6 seconds).
2. A pretrained ResNet-18 turns each frame into 512 features.
3. The TV-RNN reads the features in order. Its weights change every 5 frames (1 second), and the hidden state carries over between windows.
4. After every frame the model gives a probability for each behavior, so a prediction is available early.
5. The app shows the predicted behavior, its confidence, the earliest second at which the prediction became reliable (stable and at least 60% confident), and how the prediction changed over time.


## Current features

- Video upload with a choice of how many seconds the model may see (1 to 6)
- Early behavior prediction with confidence, top 3 results and a time-based prediction table
- Prediction history stored in the database
- Training from labelled folders, with resume support when new videos are added
