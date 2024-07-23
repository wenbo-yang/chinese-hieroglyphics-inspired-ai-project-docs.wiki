# Abstract 
Ancient Chinese characters, which are referred to as “oracle bone scripts (甲骨文, not to be confused with the company Oracle)”, are hieroglyphic characters. These characters are essentially “low resolution” pictures that magnify the unique features of objects or even actions. We can actually use these characters as heuristic guidelines in setting up AI models for object or action recognition.

1) Since these characters already capture features, we should be able to create models based on these exemplified feature for training. We could consider this to be parallel to edge detection in CNNs. Using these characters making the training and image recognition semi-transparent through neural-networks.

2) characters can describe action and further more if we can't get action directly, we can use the unique features of Chinese characters to “infer” an action and test for that action through a model constructed for that action. (This is a mouthful, but explained below) 

3) In 2) when we "infer" a meaning we actually use the composition method to compose a character. Many characters in Chinese language is composed of smaller components, when we identify individual components and then put them together, they may compose into a new character. This character again will generally describe the situation. The question is only how we are going to put these smaller components together. 

4) One more unique feature of Chinese language is that, ancient chinese language does not have grammar. This makes sense, because each character is a “description of something” of its own. They are self contained. Lobbing these characters together may make sense. We may still need to employ a language model of ancient Chinese literature to do this. 

5) Certainly the concern is that we should not expect ancient Chinese characters to fit every situation. I can confirm there is no character for a cell-phone or a PC. Once we understand the basic features of these ancient characters, we can even further invent our own characters to further serve the above purposes.

Of course, with all these features, we should not expect this to replace other CNN filters, but rather one more tool in the tool box. Consider this to be one more filter in the convolution part of CNNs.

# 1. One more filter in CNNs
Convolutional neural-networks (CNNs) are used for pattern/image recognition. The convolution part magnifies the features of an object. Those features most likely resides on the edge of different objects. However this is not how human beings read objects, which leads to the topic of this initiative. First of all, let’s look at some recent papers that human beings recognize an [object by perceiving its skeletal abstraction](https://www.scientificamerican.com/article/no-bones-about-it-people-recognize-objects-by-visualizing-their-skeletons/) (also [here ](https://www.nature.com/articles/s41598-019-45268-y)and [here](https://news.emory.edu/stories/2019/08/esc_skeletal_shapes/campus.html)). This may be scientific validation and justification of what should be obvious since drawing of cavemen or even stick figures drawn by children. One can imagine there is a direct link from prehistoric ancient drawings to ancient hieroglyphic characters. Ancient Chinese characters are hieroglyphic. And these hieroglyphic characters happen to be skeletal abstractions of items. Ancient Egyptians are hieroglyphic too, but decoding ancient Egyptian is a monumental task of its own. Luckily on the other hand, there is a clear M:1:1:1:1 mapping from ancient tortoise and Oracle Bone script (甲骨文）to Bronze script (金文) to Xiao Zhuan (小篆 a curly calligraphic writing style) to traditional Chinese (繁体) to the most recent simplified Chinese and plenty of literature in between. (NOTE: Yes M means many, Chinese characters have been regulated over the years, so there could be many characters or styles of the same character denoting the same object.)


Now let’s look at some characters 
Figure 1: che character

![che_cart](https://github.com/wenbo-yang/chinese-hieroglyphics-inspired-ai-project-docs/blob/master/vision_document_pics/figure_1_che_cart.png)

Figure 1A: another variation

![che_cart_variation](https://github.com/wenbo-yang/chinese-hieroglyphics-inspired-ai-project-docs/blob/master/vision_document_pics/figure_1_che_cart_2.png)

This means a cart (车) or vehicle or quite coincidentally resembles a car. 

Figure 2: che cart character progression:

![che_cart_character_progression](https://github.com/wenbo-yang/chinese-hieroglyphics-inspired-ai-project-docs/blob/master/vision_document_pics/figure_2_che_character_progression.png)

And we can see there is a direct mapping from ancient to current Chinese characters. 
 
There are plenty of other examples, some look more like the underlying object, some less. But the point is that the mapping itself has been done for you. (This is a goat or sheep).

Figure 3 goat:

![goat_character_progression](https://github.com/wenbo-yang/chinese-hieroglyphics-inspired-ai-project-docs/blob/master/vision_document_pics/figure_3_yang_goat_character_progression.png))

To make things a bit more interesting, this is “ox/cow”. You can see that in oracle bone script (left most). The visual difference between a goat and an ox/cow is the curvature of the horns.

Figure 4 bovine

![bovine_character_progression](https://github.com/wenbo-yang/chinese-hieroglyphics-inspired-ai-project-docs/blob/master/vision_document_pics/figure_4_niu_bovine_character_progression.png)

To put things together, [the re-discovery of skeletal abstraction from the recent scientific literature](https://www.scientificamerican.com/article/no-bones-about-it-people-recognize-objects-by-visualizing-their-skeletons/) and Chinese characters from not so recent years, one can see that if we construct a skeletal abstraction of objects in a complex scenery, some of the skeletons may be directly mapped to ancient Chinese characters and thus the convolution part of the CNN (or we can refer to this as skeletonization part) becomes semi transparent.

Now let’s look at this example of a goat. Image there is an adequately trained CNNs that could identify different animals. In order to recognize this image,  I need to pass that image into the CNNs and select the one with the highest confidence. The CNNs may have 32 filters each with 3 channels of color, etc.
 
Figure 5: image through neural network

![image_through_neural_network](https://github.com/wenbo-yang/chinese-hieroglyphics-inspired-ai-project-docs/blob/master/vision_document_pics/figure_5_goat_weight_through_neural_networks.png)

Now, if I construct a skeletal abstraction of that image. We are looking at the a low resolution, black and white (so no RGB channels), and very sparse data.

Figure 6: goat with matching skeleton

![goat_with_matching_skeleton](https://github.com/wenbo-yang/chinese-hieroglyphics-inspired-ai-project-docs/blob/master/vision_document_pics/figure_6_goat_with_matching_skeleton.png)

Figure 7: goat skeleton through skeleton trained network

![skeleton_through_skeleton_trained_neural_network](https://github.com/wenbo-yang/chinese-hieroglyphics-inspired-ai-project-docs/blob/master/vision_document_pics/figure_7_image_recognition_with_skeleton.png)

NOTE: Now the obvious short fall of this is that ancient Chinese could not have mobile phones, computers or many other modern inventions, then how would we be able to map those? If ancient Chinese could invent the characters, why couldn’t the modern AI invent those as well? We can use the same algorithms to draw up the skeletal abstractions of a modern object. Then congregate all the abstractions, and let them morph into a “character”, and continue to morph into curly style, traditional style, even simplified style. (Food for thought.)

# 2. Use characters to "guess" actions
To really have a general purpose AI, we have to be-able to extract "meaning" from videos. Video is processed as a stack of images. Fundamentally, the current AI can determine that one stack of images forms to the model trained by other stacks of images. Often this needs human input as well. On one hand, this extends the current machine learning philosophy and is easy to achieve, on the other hand this would encounter scalability and often requires human intervention in order to adequately train the models. The difference between a video and a still picture is that video has things moving. This “moving” is that someone or something is performing an “action”. This action defines the content of this video as the highest abstraction. If we use the same concept of skeletal mapping, and map the skeletons into “symbols”, it will be very easy to categorize this video. Better yet, if these “symbols” happen to be Chinese characters, it suddenly becomes humanly readable. 

Let’s look at a simple example of a person walking.

Figure 8: character for walking 

![bu_character_walking](https://github.com/wenbo-yang/chinese-hieroglyphics-inspired-ai-project-docs/blob/master/vision_document_pics/figure_8_walk_foot.png)

This depicts two feet on the ground, one after another. This is hard to directly map into skeleton abstraction.

Imaging a video, we can dice the video into a stack of images, in those images, we can construct each image of a human into a symbol. These symbols would look like the following “||人人大大人人||人人大大人人||”, we can apply simple rules to collapse the repetitive chars and get “|人大人|人大人|”. This set of symbols, although are not humanly readable, form very recognizable patterns for humans or computers. And constructing models based on these symbols is much simpler than constructing models based on raw images. However, this still needs human intervention to map these into humanly readable characters. (行: walking).

Now, image we can construct a character, and use that to represent human walking, what would that look like? (you guessed it)

Figure 9: symbol for walking

![symbol_for_walking](https://github.com/wenbo-yang/chinese-hieroglyphics-inspired-ai-project-docs/blob/master/vision_document_pics/figure_9_walk_symbol.png)

Figure 10: character for walking

![skeletonized_symbol_as_character_for_walking](https://github.com/wenbo-yang/chinese-hieroglyphics-inspired-ai-project-docs/blob/master/vision_document_pics/figure_10_walk_skeletonized_character_like.png)

Let’s look at another example of a person running. 

Figure 11: character for running (zou)

![zou_character_for_running](https://github.com/wenbo-yang/chinese-hieroglyphics-inspired-ai-project-docs/blob/master/vision_document_pics/figure_11_zou_character_run.png)

In this example, it’s quit easy to map that into “走”, which in ancient Chinese means “running”.

Figure 12: zou running character progression

![zou_character_progression](https://github.com/wenbo-yang/chinese-hieroglyphics-inspired-ai-project-docs/blob/master/vision_document_pics/figure_12_run_zou_character_progression.png)

let’s look at the example of “running fast” (奔)

Figure 13: ben running fast character progression

![ben_character_progression](https://github.com/wenbo-yang/chinese-hieroglyphics-inspired-ai-project-docs/blob/master/vision_document_pics/figure_13_run_fast_ben_character_progression.png)

In this example, we can see that this actually means “running with more foot on the ground”. 

In the previous two examples, both of these videos are characterized into “actions” (walking, running). The moving part of those two videos are both the whole human body. When we construct the model, we can always focus on the “moving” part. If the whole body is moving then the whole body is to be mapped. If the hand is moving then we can focus on the hand. If the movement cannot be directly mapped into a character, we can still use the Chinese character as a guideline. Chinese characters have already defined almost all actions related to hands (please take a look at the following snippet: https://zd.hwxnet.com/bushou/hwxE6hwx89hwx8C-3.html). And we can insert this to the machine learning feedback loop. The good thing is that Chinese characters have already defined these associations. Other languages do not offer such luxury. 

Figure 14: characters related to hand

![characters_related_to_hand](https://github.com/wenbo-yang/chinese-hieroglyphics-inspired-ai-project-docs/blob/master/vision_document_pics/figure_14_characters_with_reference_to_hand.png)

And not all movements are equally important. The following picture should offer a guideline on how to “weight” body part movement, when a person is “walking and chewing gum at the same time”. We should have bigger weighting for head, hand and foot, but smaller weighting for other parts of the body.

Figure 15: weighting for human body

![psychological_weighting_for_human_action_recognition](https://github.com/wenbo-yang/chinese-hieroglyphics-inspired-ai-project-docs/blob/master/vision_document_pics/figure_15_weighting_for_prioritizing_weight.png)

(find reference for this picture)

# 3. Using the smaller characters to compose a more complex character 
Chinese characters offer very high level abstractions of an action. A character on its own has meaning. Many characters can be a verb, a noun, an adjective and even an adverb in different situations. An example of this is the “cook vs waiter” example. This is a very classic example of training an AI model to differentiate between two types of people based on visual cues. However, a cook is a cook because he cooks. A waiter is a waiter because he waits tables and serves food.

Figure 16: cook waiter example

![cook_waiter_example](https://github.com/wenbo-yang/chinese-hieroglyphics-inspired-ai-project-docs/blob/master/vision_document_pics/figure_16_cook_waiter.png)

In the classic cook vs waiter example, two Chinese characters 厨 (cook) and 侍 (server, waiter) describes two situations. For 厨 (cook), we can see that person holding a wok over fire. And for 侍 (waiter, server), we can see that a person holding a plate with hot air coming out and bowing towards another person. We can see that in both cases, we have similar constructs of more elemental parts: a person, with hand sticking out, holding dishes over fire or over his head and hot air, etc. And when we put things together, characters are formed. On the other hand, we can imagine what would ANN models do in this situation and the amount of training needed to tell that a person is cooking or a person is serving food. 

Figure 17: cook

![cook_character_decomposition](https://github.com/wenbo-yang/chinese-hieroglyphics-inspired-ai-project-docs/blob/master/vision_document_pics/figure_17_cook.png)

Figure 18: waiter

![waiter_character_decomposition](https://github.com/wenbo-yang/chinese-hieroglyphics-inspired-ai-project-docs/blob/master/vision_document_pics/figure_18_waiter.png)

Of course, Chinese characters are high level skeletal abstractions, they do not work in all situations. For example, the first picture offered above, using Chinese characters would not yield any positive result. We can probably construct that there are two people. one is holding a knife and the other holding a box and that’s it. 

# 4. Using Chinese characters to extract “meaning”
One characteristic of ancient Chinese language (currently referred as 文言文) is that there is no "grammar", not in the western language sense anyway. One example is that a page of English can be translated to half a page of Chinese. And if we further translate to ancient Chinese (文言文)，it may be only a handful of lines. This makes sense because, Chinese characters are self contained entities. They can serve meaning on their own or thrown together to become a “word”. Throwing a bunch of characters may mean something. Whereas in languages like English, throwing a bunch of words doesn't make a meaningful sentence. To make the matter worse, these words are recognized as objects, they lack proper verbs to construct a syntactically meaningful phrase. Chinese characters on the other hand, due to being self contained, the order of the characters mean less than their western language counterparts. Simply throwing Chinese characters together could still mean something. If we treat these thrown-in characters as ancient Chinese literature, and process them using NLP models, we have the potential to translate them into modern Chinese language. Modern Chinese language can be translated into other languages. If this works, we have some exposure to the inner workings of AI ANN models, and it could serve as a bridge for human-AI communication. 

In a more practical manner, at least, ANN models can detect things, working with Chinese character AI. A set of characters are produced. The set of characters are processed using NLP models to generate a few sentences of descriptions. These descriptions can further be cataloged and feedback into ANN models thus enable faster search and training.  

Using the cook and waiter example above, ANN models can recognize two people, one cook, one waiter, we can throw this result into the character AI. 

Character AI can perform a graph search. Since all words related to cooking are associated already in Chinese language we have some directions in further querying ANNs for objects. For example, we can send this picture to kitchen ANN to see if this picture is a kitchen. That association is not automatic in the English language. At the same time, character AI can direct this picture or this person to see if this cook is a famous chef. As well as trying to see what this person is cooking or not?

Figure 19: characters related to cook

![characters_related_to_cook](https://github.com/wenbo-yang/chinese-hieroglyphics-inspired-ai-project-docs/blob/master/vision_document_pics/figure_19_words_related_to_cook.png)

When these answers are returned, we can generate a description (maybe with some help of NLP models) for this picture:  a waiter and a cook are in a kitchen. That cook is not a renowned chef. That cook is not cooking. This description is a comprehensible description. That description can further be cataloged and processed. 

In summary, (TL;DR;) what we can achieve is to look at a picture and let the AI talk/write about that picture and do that fast and efficiently. Much like how we train and educate primary school children. 

# 5. Vision for the future
When a human (i.e. you) responds to a situation, that person first has to recognize the situation, and then come up with a response. So two parts are needed in this simple script: situation and response. Now imagine you need to teach this script to another person. You can re-enact that situation, and teach through observations or most likely you are using language. You are using language to describe the situation and using language to describe the response to the situation. This is where Chinese language offers the unique characteristic in transforming the situation (as described in above sections). Also if corresponding responses are also written in Chinese, we can also imagine using Chinese characters to organize data to be fed into the AI model. And on top of the ANNs, we can construct a layer of human understandable language. With this layer constructed, we are using tons of small models and can operate really fast. We may be one step closer to general purpose AI. 

  



