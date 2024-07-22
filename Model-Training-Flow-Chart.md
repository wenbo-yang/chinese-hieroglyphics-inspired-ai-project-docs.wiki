Model training consists of processing an image into its skeletonized version and process it more and them pass them down to model training storage. It is important to organize data into its respective matching characters, so we can update and insert more data later on.

## Model training data flow chart:
![model_training_data_flow_chart](https://github.com/wenbo-yang/chinese-hieroglyphics-inspired-ai-project-docs/blob/master/model_training_flow_chart/model_training_data_flow_chart.png)

Training Data Storage Data Model: 
```
[
    {
        id: hashed_character_uuid_for_走, // using character to hash a key for uuid (is this really needed, maybe for globlization)```
        content: {
            char: '走',
            friendlyName: 'run', // culturally agnostic name for characters
            data: [
                        ['hashKey1', 'compressed_binary_string'], 
                        ['hashKey2', 'compressed_binary_string']
                        // ...
            ]
        }
    },
    {
        id: hashed_character_uuid_for_奔,
        content: {
        char: '奔',
        friendlyName: 'run_fast',
        data: [
            //...
        ]
    },
    // ...
]
```

Culturally friendly name (friendlyName) is provided to accommodate more people. 
HashKey under data is hashed using UUIDV5 and compressed binary string, this is to quickly determine whether data is duped.
Compressed_binary_string, binary string representing the prepared data including skeleton, fattened skeleton, tilted binary images.
If we pass in actually images (like PNG images) to model trainer, model trainer will be responsible for turning all of them into binary strings.

## Model flow chart
When model is trained, we will invoke these images and train neural networks with these images, 
Flow chart
![model training model flow char](https://github.com/wenbo-yang/chinese-hieroglyphics-inspired-ai-project-docs/blob/master/model_training_flow_chart/model_flow_chart.png)

Character Model Data Model: 
```
{
    executionId: 'uuid_for_execution',
    updated: 1721619719141, // time stamp
    status: 'FINISHED', // status among CREATED, INPROGRESS, FINISHED, NO
    modelPath: 'path_to_model_where_it_is_saved'
}
```
Since models are generally big even 30x30 image models are in the 100s of MBs, we need to save it to an actual storage. 



