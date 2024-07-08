# Pictures coming up

# Abstract 
Ancient Chinese characters, which are referred to as “oracle bone scripts”, are hieroglyphic characters. These characters are essentially “low resolution” pictures that magnify the unique features of objects or even actions. We can actually use these characters as heuristical guidelines in setting up AI models for object or action recognition. 

1) Since these characters already capture features, we should be able to create models based on these exemplified feature for training. We could consider this to be parallel to edge detection in CNNs. 

2) If we fail at the “low-resolution” approach, we can use the unique features of Chinese characters to “infer” an action and test for that action through a model constructed for that action. (This is a mouthful, but explained below) 

3) Now, imagine we are looking at a complex scene or even video with objects and actions and we want to be able to describe that scene, the added advantage of using the Chinese characters is that the process of this describing the scene become semi-transparent. 

4) One more unique feature of Chinese language is that, ancient chinese language does not have grammar. This makes sense, because each character is a “description of something” of its own. They are self contained. Lobbing these characters together may make sense. We may still need to employ a language model of ancient Chinese literature to do this. 

5) Certainly the concern is that we should not expect ancient Chinese characters to fit every situation. I can confirm there is no character for a cell-phone or a PC. Once we understand the basic features of these ancient characters, we can even further invent our own characters to further serve the above purposes.

Of course, with all these features, we should not expect this to replace other CNN models, but rather one more tool in the tool box. 

# 1. One more layer in CNNs
Convolutional neural-networks (CNNs) are used for pattern/image recognition. The convolution part magnifies the features of an object. Those features most likely resides on the edge of different objects. However this is not how human beings read objects, which leads to the topic of this initiative. First of all, let’s look at some recent papers that human beings recognize an [object by perceiving its skeletal abstraction](https://www.scientificamerican.com/article/no-bones-about-it-people-recognize-objects-by-visualizing-their-skeletons/) (also [here ](https://www.nature.com/articles/s41598-019-45268-y)and [here](https://news.emory.edu/stories/2019/08/esc_skeletal_shapes/campus.html)). This may be scientific validation and justification of what should be obvious since drawing of cavemen or even stick figures drawn by children. One can imagine there is a direct link from prehistoric ancient drawings to ancient hieroglyphic characters. Ancient Chinese characters are hieroglyphic. And these hieroglyphic characters happen to be skeletal abstractions of items. Ancient Egyptians are hieroglyphic too, but decoding ancient Egyptian is a monumental task of its own. Luckily on the other hand, there is a clear M:1:1:1:1 mapping from ancient tortoise and Oracle Bone script (甲骨文）to Bronze script (金文) to Xiao Zhuan (小篆 a curly calligraphic writing style) to traditional Chinese (繁体) to the most recent simplified Chinese and plenty of literature in between. (NOTE: Yes M means many, Chinese characters have been regulated over the years, so there could be many characters or styles of the same character denoting the same object.)


Now let’s look at some characters 

This means a cart (车) or vehicle or quite coincidentally resembles a car. 
Figure 1
Figure 2

And we can see there is a direct mapping from ancient to current Chinese characters. (And in this instance, there are multiple depictions of the same object.)

 
There are plenty of other examples, some look more like the underlying object, some less. But the point is that the mapping itself has been done for you. (This is a goat or sheep).  
Figure 3

To make things a bit more interesting, this is “ox/cow”. You can see that in oracle bone script (left most). The visual difference between a goat and an ox/cow is the curvature of the horns. 
Figure 4

To put things together, [the re-discovery of skeletal abstraction from the recent scientific literature](https://www.scientificamerican.com/article/no-bones-about-it-people-recognize-objects-by-visualizing-their-skeletons/) and Chinese characters from not so recent years, one can see that if we construct a skeletal abstraction of objects in a complex scenery, some of the skeletons may be directly mapped to ancient Chinese characters and thus greatly reduce CNN usage and complexity.


Now let’s look at this example of a goat. Also I have a number of (10) adequately trained CNNs that could identify different animals. In order to recognize this image,  I need to pass that image into all of the CNNs and select the one with the highest confidence.  
Figure 4

Now, if I construct a skeletal abstraction of that image. With each line drawn I can match it with lists of characters and I will eventually get a match. Just like what you do with recognizing handwriting on a phone or tablet. And when I get a match I can further verify that with an established ANN and if the confidence is high enough then it is a goat. Or even if I have two character candidates I can send it to both goat and bovine for verification. 
Figure 5


NOTE: Now the obvious short fall of this is that ancient Chinese could not have mobile phones, computers or many other modern inventions, then how would we be able to map those? If ancient Chinese could invent the characters, why couldn’t the modern AI invent those as well? We can use the same algorithms to draw up the skeletal abstractions of a modern object. Then congregate all the abstractions, and let them morph into a “character”, and continue to morph into curly style, traditional style, even simplified style. (Food for thought.)

# 2. Use characters to pre-determine actions
Scalability issue is especially problematic in video processing. In the AI sphere, video is processed as a stack of images. Fundamentally, the current AI can determine that one stack of images forms to the model trained by other stacks of images. Often this needs human input as well. On one hand, this extends the current machine learning philosophy and is easy to achieve, on the other hand this amplifies the weakness of current machine learning. If image processing encounters scalability issues, then it portends that video is even worse. The difference between a video and a still picture is that video has things moving. This “moving” is that someone or something is performing an “action”. This action defines the content of this video as the highest abstraction. If we use the same concept of skeletal mapping, and map the skeletons into “symbols”, it will be very easy to categorize this video. Better yet, if these “symbols” happen to be Chinese characters, it suddenly becomes humanly readable. 

Let’s look at a simple example of a person walking. 


This depicts two feet on the ground, one after another. 

In this example, we can dice the video into a stack of images, in those images, we can construct each image of a human into a symbol. These symbols would look like the following “||人人大大人人||人人大大人人||”, we can apply simple rules to collapse the repetitive chars and get “|人大人|人大人|”. This set of symbols, although are not humanly readable, form very recognizable patterns for humans or computers. And constructing models based on these symbols is much simpler than constructing models based on raw images. However, this still needs human intervention to map these into humanly readable characters. (行: walking)

Let’s look at another example of a person running. 



In this example, it’s quit easy to map that into “走”, which in ancient Chinese means “running”. 


let’s look at the example of “running fast” (奔)


In this example, we can see that this actually means “running with more foot on the ground”. 

In the previous two examples, both of these videos are characterized into “actions” (walking, running). The moving part of those two videos are both the whole human body. We can always focus on the “moving” part. If the whole body is moving then the whole body is to be mapped. If the hand is moving then we can focus on the hand. If the movement cannot be directly mapped into a character, we can still use the Chinese character as a guideline. Chinese characters have already defined almost all actions related to hands (please take a look at the following snippet: https://zd.hwxnet.com/bushou/hwxE6hwx89hwx8C-3.html). And we can insert this to the machine learning feedback loop. The good thing is that Chinese characters have already defined these associations. Other languages do not offer such luxury. 

Please refer to the following logic for the mapping system. 


And not all movements are equally important. The following picture should offer a guideline on how to “weight” body part movement, when a person is “walking and chewing gum at the same time”.  We should have bigger weighting for head, hand and foot, but smaller weighting for other parts of the body.



(find reference for this picture)

# 3. Using the characters to infer “Utilities” 
Chinese characters offer very high level abstractions of an action. A character on its own has meaning. Many characters can be a verb, a noun, an adjective and even an adverb in different situations. An example of this is the “cook vs waiter” example. This is a very classic example of training an AI model to differentiate between two types of people based on visual cues. However, a cook is a cook because he cooks. A waiter is a waiter because he waits tables and serves food.  


In the classic cook vs waiter example, two Chinese characters 厨 (cook) and 侍 (server, waiter) describes two situations. For 厨 (cook), we can see that person holding a wok over fire. And for 侍 (waiter, server), we can see that a person holding a plate with hot air coming out and bowing towards another person. We can see that in both cases, we have similar constructs of more elemental parts: a person, with hand sticking out, holding dishes over fire or over his head and hot air, etc. And when we put things together, characters are formed. On the other hand, we can imagine what would ANN models do in this situation and the amount of training needed to tell that a person is cooking or a person is serving food. 


Of course, Chinese characters are high level skeletal abstractions, they do not work in all situations. For example, the first picture offered above, using Chinese characters would not yield any positive result. We can probably construct that there are two people, and that’s it. 

# 4. Using Chinese characters to extract “meaning”
Chinese characters are self contained entities. They can serve meaning on their own or thrown together to become a “word”. Throwing a bunch of characters may mean something. Whereas in languages like English, throwing a bunch of words doesn't make a meaningful sentence. To make the matter worse, these words are recognized as objects, they lack proper verbs to construct a syntactically meaningful phrase.Chinese characters on the other hand, due to being self contained, the order of the characters mean less than their western language counterparts. Furthermore, there is no “grammar” per se in ancient Chinese. Simply throwing Chinese characters together could still mean something. If we treat these thrown-in characters as ancient Chinese literature, and process them using NLP models, we have the potential to translate them into modern Chinese language. Modern Chinese language can be translated into other languages. If this works, we have some exposure to the inner workings of AI ANN models, and it could serve as a bridge for human-AI communication. 

In a more practical manner, at least, ANN models can detect things, working with Chinese character AI. A set of characters are produced. The set of characters are processed using NLP models to generate a few sentences of descriptions. These descriptions can further be cataloged and feedback into ANN models thus enable faster search and training.  

Using the cook and waiter example above, ANN models can recognize two people, one cook, one waiter, we can throw this result into the character AI. 

Character AI can perform a graph search. Since all words related to cooking are associated already in Chinese language we have some directions in further querying ANNs for objects. For example, we can send this picture to kitchen ANN to see if this picture is a kitchen. That association is not automatic in the English language. At the same time, character AI can direct this picture or this person to see if this cook is a famous chef. As well as trying to see what this person is cooking or not? 

When these answers are returned, we can generate a description (maybe with some help of NLP models) for this picture:  a waiter and a cook are in a kitchen. That cook is not a renowned chef. That cook is not cooking. This description is a comprehensible description. That description can further be cataloged and processed. 

In summary, (TL;DR;) what we can achieve is to look at a picture and let the AI talk/write about that picture and do that fast and efficiently. Much like how we train and educate primary school children. 

# 5. Vision for the future
When a human (i.e. you) responds to a situation, that person first has to recognize the situation, and then come up with a response. So two parts are needed in this simple script: situation and response. Now imagine you need to teach this script to another person. You can re-enact that situation, and teach through observations or most likely you are using language. You are using language to describe the situation and using language to describe the response to the situation. This is where Chinese language offers the unique characteristic in transforming the situation (as described in above sections). Also if corresponding responses are also written in Chinese, we can also imagine using Chinese characters to organize data to be fed into the AI model. And on top of the ANNs, we can construct a layer of human understandable language. With this layer constructed, we are using tons of small models and can operate really fast. We may be one step closer to general purpose AI. 

  



