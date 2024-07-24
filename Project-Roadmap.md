Consider this to be a gigantic prototyping effort. I imagine 80% of the effort or work will be done in terms of trying to process image or coming up with a set of image processing algorithms that would fit most of the situation.  

## Step 1: Prototyping：
1.1) Implement thinning functionality so that we can turn objects into skeletons. 

1.2) Using any framework to build neural-network

1.3) Train with skeletonized images

1.4) Train with fattened skeletonized images

1.5) Test neural network using data that is different than trained images. Test data would still but also go through thinning and fattening process.

Status **Done** 
Comment: of course it works, this does not violate how neural network is trained or utilized.

## Step 2: Training network using PyTorch
2.1) Replace training with PyTorch, since everybody is using that

2.2) Try apply convolution on existing skeletonized and fattened image and compare results

2.3) Implement data training flow components

2.4) Implement conventional CNN for training validation

2.5) Implement edge exposing layer and use that layer blacken an image.


## Step 3: Implement "Imagine" layer
Chinese characters are generally sideway, frontal, or top description of an object. In terms of image processing we should be able to do this without having to 

3.1) Turn object in image sideway

3.2) Turn object top view

## Step 4: Have video processing capability
The simplest implementation can be done in parallel with step 3. We only need this to work in "perfect" situation

4.1) be able to determine car is running

4.2) be able to differentiate the car is running fast or slow

4.3) be able to determine a person is walking, running, or running fast (行，走，奔)

4.4) be able to determine a child is walking, running, or running fast (行，走，奔)

4.4) be able to determine a toddler is walking, running, or running fast (行，走，奔)

## Step 5: construct model for "hand" actions
After we have video capability, we can try to construct models with simple hand actions

5.1) tbd
