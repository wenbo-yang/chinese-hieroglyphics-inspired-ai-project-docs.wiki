When we have an image, we will first pass them through Image Detector component. Image detector is a pass through that abstracts the process. 
Image detector then pass down to Image Preprocessor component. Image Preprocessor is responsible for slice and dice the images into individual objects. These objects are then blackened and edge blurred. These blackened and blurred images are then passed done to Skeletonizer. After receiving the skeletonized images, Image Preprocessor will return to Image Detector. Image Detector will also fatten the skeletonized images a bit so that they match the fattened skeletons during model training. Finally, with all data prepared and processed, we will pass down to Model Runner to run these images through trained neural network. 


## Image Recognition Flow Chart
![image_recognition_flow_chart](https://github.com/wenbo-yang/chinese-hieroglyphics-inspired-ai-project-docs/blob/master/image_recognition_flow_chart/image_recognition_flow_chart.png)

