THESE ARE WORK IN PROGRESS, DATA MODELS will be updated
When we have an image, we will first pass them through Image Detector component. Image detector is a pass through that abstracts the process. Image detector then pass down to Image Preprocessor component. Image Preprocessor is responsible for slice and dice the images into individual objects. These objects are then blackened and edge blurred. These blackened and blurred images are then passed done to Skeletonizer. After receiving the skeletonized images, Image Preprocessor will return to Image Detector. Image Detector will also fatten the skeletonized images a bit so that they match the fattened skeletons during model training. Finally, with all data prepared and processed, we will pass down to Model Runner to run these images through trained neural network. 


## Image Recognition Flow Chart
![image_recognition_flow_chart](https://github.com/wenbo-yang/chinese-hieroglyphics-inspired-ai-project-docs/blob/master/image_recognition_flow_chart/image_recognition_flow_chart.png)

Model Runner Data Model:
Model Runner simply run the image through neural network and output and weighting, 
```
{
    imageId: 'uuid' // uuid for that particular image, hashed by compressed data
    outputs: [
        {
            output: 'char' // what is recognized as, top 3 top 2 is returned
            weighting: number // weighting
        }, 
        {
            output: 'char' // what is recognized a
            weighting: number // weighting
        },
        ...
    ]
}
```

The result from Model Runner, will further be processed by Image detector to add on some additional information. These information are being returned from Image Preprocessor, when it extract the images. 

Recognized Image Result Data Model
```
{
    imageId: 'uuid' // uuid for that particular image, hashed by compressed data
    boundingRect: {
        topLeft: Point, // point structure consists of r and c information Point: {r, c};
        bottomRight: Point,
    },
    skeleton: string, // 30x30 (default or what is configured) binary string for passing down to Model Runner
    skeletonFattened: string, // 30 x30 (default or what is configured) binary string for passing down to Model Runner
    skeletonImage: string // compressed png image for skeleton
    skeletonFattenedImage: string // compressed png image for fattened skeleton
    outputs: [
        {
            output: 'char' // what is recognized as, top 3 top 2 is returned
            weighting: number // weighting
        }, 
        {
            output: 'char' // what is recognized a
            weighting: number // weighting
        },
        ...
    ]
}
```
