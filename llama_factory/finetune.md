数据准备为list。

把数据添加到LLaMA-Factory-main中的data文件夹下。

数据格式为：

[
    {
        "text": "文本内容",
        "quadruple_list": [
            {
                "subject": "主体",
                "attribute": "属性",
                "value": "值",
                "polarity": "极性"
            },
            ...
        ]
    },
    ...
]

在examples中选择要使用哪一种方式来进行微调。我使用的是train_lora的方式和目录，将其放在其下面的目录下。
编写属于自己的yaml文件。


微调结束后使用inference目录下的yaml文件来启动自己微调的模型。

需要在dataset_info.json这里面配置数据。

普通单机多卡lora的情况下
单机多卡的微调任务：
显存情况：

+-----------------------------------------+------------------------+----------------------+
|   1  Tesla V100S-PCIE-32GB          Off |   00000000:00:07.0 Off |                    0 |
| N/A   61C    P0            241W /  250W |   26320MiB /  32768MiB |    100%      Default |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+
|   2  Tesla V100S-PCIE-32GB          Off |   00000000:00:08.0 Off |                    0 |
| N/A   63C    P0            236W /  250W |   28996MiB /  32768MiB |    100%      Default |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+
|   3  Tesla V100S-PCIE-32GB          Off |   00000000:00:09.0 Off |                    0 |
| N/A   61C    P0            237W /  250W |   28040MiB /  32768MiB |    100%      Default |
|                                         |                        |                  N/A |



[INFO|2025-09-24 17:28:53] llamafactory.model.model_utils.checkpointing:143 >> Gradient checkpointing enabled.
[INFO|2025-09-24 17:28:53] llamafactory.model.model_utils.attention:143 >> Using torch SDPA for faster training and inference.
[INFO|2025-09-24 17:28:53] llamafactory.model.adapter:143 >> Upcasting trainable params to float32.
[INFO|2025-09-24 17:28:53] llamafactory.model.adapter:143 >> Fine-tuning method: LoRA
No label_names provided for model class `PeftModelForCausalLM`. Since `PeftModel` hides base models input arguments, if label_names is not given, label_names can't be set automatically within `Trainer`. Note that empty label_names list will be used instead.
No label_names provided for model class `PeftModelForCausalLM`. Since `PeftModel` hides base models input arguments, if label_names is not given, label_names can't be set automatically within `Trainer`. Note that empty label_names list will be used instead.
[INFO|2025-09-24 17:28:55] llamafactory.model.loader:143 >> trainable params: 67,108,864 || all params: 32,830,985,216 || trainable%: 0.2044
Detected kernel version 3.10.0, which is below the recommended minimum of 5.5.0; this can cause the process to hang. It is recommended to upgrade the kernel to the minimum version or higher.
[INFO|trainer.py:748] 2025-09-24 17:28:55,766 >> Using auto half precision backend
[WARNING|trainer.py:783] 2025-09-24 17:28:55,768 >> No label_names provided for model class `PeftModelForCausalLM`. Since `PeftModel` hides base models input arguments, if label_names is not given, label_names can't be set automatically within `Trainer`. Note that empty label_names list will be used instead.
[INFO|trainer.py:2414] 2025-09-24 17:28:59,251 >> ***** Running training *****
[INFO|trainer.py:2415] 2025-09-24 17:28:59,251 >>   Num examples = 900
[INFO|trainer.py:2416] 2025-09-24 17:28:59,251 >>   Num Epochs = 5
[INFO|trainer.py:2417] 2025-09-24 17:28:59,251 >>   Instantaneous batch size per device = 1
[INFO|trainer.py:2420] 2025-09-24 17:28:59,251 >>   Total train batch size (w. parallel, distributed & accumulation) = 48
[INFO|trainer.py:2421] 2025-09-24 17:28:59,251 >>   Gradient Accumulation steps = 16
[INFO|trainer.py:2422] 2025-09-24 17:28:59,251 >>   Total optimization steps = 90
[INFO|trainer.py:2423] 2025-09-24 17:28:59,260 >>   Number of trainable parameters = 67,108,864
{'loss': 1.2549, 'grad_norm': 0.5441731214523315, 'learning_rate': 0.0002, 'epoch': 0.53}                                              
{'loss': 0.3586, 'grad_norm': 0.2309342473745346, 'learning_rate': 0.00019257239692688907, 'epoch': 1.11}                              
{'loss': 0.2408, 'grad_norm': 0.2016202211380005, 'learning_rate': 0.00017139297345578994, 'epoch': 1.64}                              
{'loss': 0.227, 'grad_norm': 0.27577972412109375, 'learning_rate': 0.0001396079766039157, 'epoch': 2.21}                               
{'loss': 0.1863, 'grad_norm': 0.18475420773029327, 'learning_rate': 0.00010193913317718244, 'epoch': 2.75}                             
{'loss': 0.1694, 'grad_norm': 0.23944492638111115, 'learning_rate': 6.398222751952899e-05, 'epoch': 3.32}                              
{'loss': 0.1495, 'grad_norm': 0.20384937524795532, 'learning_rate': 3.137583621312665e-05, 'epoch': 3.85}                              
{'loss': 0.1456, 'grad_norm': 0.201261505484581, 'learning_rate': 8.963705903385345e-06, 'epoch': 4.43}                                
{'loss': 0.1293, 'grad_norm': 0.21683739125728607, 'learning_rate': 7.520474957699586e-08, 'epoch': 4.96}                                            
100%|████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 90/90 [38:02<00:00, 24.85s/it][INFO|trainer.py:3984] 2025-09-24 18:07:02,388 >> Saving model checkpoint to /models/lora/sft-train/checkpoint-90
[INFO|configuration_utils.py:691] 2025-09-24 18:07:02,496 >> loading configuration file /models/models/Qwen/Qwen2___5-32B-Instruct/config.json
[INFO|configuration_utils.py:765] 2025-09-24 18:07:02,497 >> Model config Qwen2Config {
  "architectures": [
    "Qwen2ForCausalLM"
  ],
  "attention_dropout": 0.0,
  "bos_token_id": 151643,
  "eos_token_id": 151645,
  "hidden_act": "silu",
  "hidden_size": 5120,
  "initializer_range": 0.02,
  "intermediate_size": 27648,
  "max_position_embeddings": 32768,
  "max_window_layers": 70,
  "model_type": "qwen2",
  "num_attention_heads": 40,
  "num_hidden_layers": 64,
  "num_key_value_heads": 8,
  "rms_norm_eps": 1e-06,
  "rope_scaling": null,
  "rope_theta": 1000000.0,
  "sliding_window": 131072,
  "tie_word_embeddings": false,
  "torch_dtype": "bfloat16",
  "transformers_version": "4.51.1",
  "use_cache": true,
  "use_sliding_window": false,
  "vocab_size": 152064
}

[INFO|tokenization_utils_base.py:2510] 2025-09-24 18:07:02,908 >> tokenizer config file saved in /models/lora/sft-train/checkpoint-90/tokenizer_config.json
[INFO|tokenization_utils_base.py:2519] 2025-09-24 18:07:02,909 >> Special tokens file saved in /models/lora/sft-train/checkpoint-90/special_tokens_map.json
[INFO|trainer.py:2681] 2025-09-24 18:07:03,894 >> 

Training completed. Do not forget to share your model on huggingface.co/models =)


{'train_runtime': 2284.6338, 'train_samples_per_second': 1.97, 'train_steps_per_second': 0.039, 'train_loss': 0.31793392764197453, 'epoch': 4.96}    
100%|████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 90/90 [38:03<00:00, 25.38s/it]
[INFO|trainer.py:3984] 2025-09-24 18:07:03,897 >> Saving model checkpoint to /models/lora/sft-train
[INFO|configuration_utils.py:691] 2025-09-24 18:07:03,975 >> loading configuration file /models/models/Qwen/Qwen2___5-32B-Instruct/config.json
[INFO|configuration_utils.py:765] 2025-09-24 18:07:03,976 >> Model config Qwen2Config {
  "architectures": [
    "Qwen2ForCausalLM"
  ],
  "attention_dropout": 0.0,
  "bos_token_id": 151643,
  "eos_token_id": 151645,
  "hidden_act": "silu",
  "hidden_size": 5120,
  "initializer_range": 0.02,
  "intermediate_size": 27648,
  "max_position_embeddings": 32768,
  "max_window_layers": 70,
  "model_type": "qwen2",
  "num_attention_heads": 40,
  "num_hidden_layers": 64,
  "num_key_value_heads": 8,
  "rms_norm_eps": 1e-06,
  "rope_scaling": null,
  "rope_theta": 1000000.0,
  "sliding_window": 131072,
  "tie_word_embeddings": false,
  "torch_dtype": "bfloat16",
  "transformers_version": "4.51.1",
  "use_cache": true,
  "use_sliding_window": false,
  "vocab_size": 152064
}

[INFO|tokenization_utils_base.py:2510] 2025-09-24 18:07:04,394 >> tokenizer config file saved in /models/lora/sft-train/tokenizer_config.json
[INFO|tokenization_utils_base.py:2519] 2025-09-24 18:07:04,394 >> Special tokens file saved in /models/lora/sft-train/special_tokens_map.json
***** train metrics *****
  epoch                    =        4.96
  total_flos               = 156995026GF
  train_loss               =      0.3179
  train_runtime            =  0:38:04.63
  train_samples_per_second =        1.97
  train_steps_per_second   =       0.039
Figure saved at: /models/lora/sft-train/training_loss.png
[WARNING|2025-09-24 18:07:04] llamafactory.extras.ploting:148 >> No metric eval_loss to plot.
[WARNING|2025-09-24 18:07:04] llamafactory.extras.ploting:148 >> No metric eval_accuracy to plot.
[INFO|trainer.py:4307] 2025-09-24 18:07:04,712 >> 
***** Running Evaluation *****
[INFO|trainer.py:4309] 2025-09-24 18:07:04,712 >>   Num examples = 100
[INFO|trainer.py:4312] 2025-09-24 18:07:04,712 >>   Batch size = 1
100%|████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 34/34 [00:17<00:00,  1.96it/s]
***** eval metrics *****
  epoch                   =       4.96
  eval_loss               =     0.1838
  eval_runtime            = 0:00:17.87
  eval_samples_per_second =      5.593
  eval_steps_per_second   =      1.902
[INFO|modelcard.py:450] 2025-09-24 18:07:22,590 >> Dropping the following result as it does not have all the necessary fields:
{'task': {'name': 'Causal Language Modeling', 'type': 'text-generation'}}

ds_0的情况下

+-----------------------------------------+------------------------+----------------------+
|   1  Tesla V100S-PCIE-32GB          Off |   00000000:00:07.0 Off |                    0 |
| N/A   57C    P0            134W /  250W |   23300MiB /  32768MiB |    100%      Default |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+
|   2  Tesla V100S-PCIE-32GB          Off |   00000000:00:08.0 Off |                    0 |
| N/A   58C    P0            249W /  250W |   24548MiB /  32768MiB |    100%      Default |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+
|   3  Tesla V100S-PCIE-32GB          Off |   00000000:00:09.0 Off |                    0 |
| N/A   57C    P0            248W /  250W |   24092MiB /  32768MiB |    100%      Default |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+



[WARNING|logging.py:328] 2025-09-25 10:42:19,717 >> Sliding Window Attention is enabled but not implemented for `sdpa`; unexpected results may be encountered.
Loading checkpoint shards: 100%|████████████████████████████████████████████████████████████████████████████████████████████████████████| 17/17 [05:54<00:00, 20.85s/it]
[INFO|modeling_utils.py:4930] 2025-09-25 10:48:14,466 >> All model checkpoint weights were used when initializing Qwen2ForCausalLM.

[INFO|modeling_utils.py:4938] 2025-09-25 10:48:14,466 >> All the weights of Qwen2ForCausalLM were initialized from the model checkpoint at /models/models/Qwen/Qwen2___5-32B-Instruct.
If your task is similar to the task the model of the checkpoint was trained on, you can already use Qwen2ForCausalLM for predictions without further training.
[INFO|configuration_utils.py:1095] 2025-09-25 10:48:14,475 >> loading configuration file /models/models/Qwen/Qwen2___5-32B-Instruct/generation_config.json
[INFO|configuration_utils.py:1142] 2025-09-25 10:48:14,476 >> Generate config GenerationConfig {
  "bos_token_id": 151643,
  "do_sample": true,
  "eos_token_id": [
    151645,
    151643
  ],
  "pad_token_id": 151643,
  "repetition_penalty": 1.05,
  "temperature": 0.7,
  "top_k": 20,
  "top_p": 0.8
}

Loading checkpoint shards: 100%|████████████████████████████████████████████████████████████████████████████████████████████████████████| 17/17 [05:54<00:00, 20.85s/it]
Loading checkpoint shards: 100%|████████████████████████████████████████████████████████████████████████████████████████████████████████| 17/17 [05:54<00:00, 20.85s/it]
[INFO|2025-09-25 10:48:14] llamafactory.model.model_utils.checkpointing:143 >> Gradient checkpointing enabled.
[INFO|2025-09-25 10:48:14] llamafactory.model.model_utils.attention:143 >> Using torch SDPA for faster training and inference.
[INFO|2025-09-25 10:48:14] llamafactory.model.adapter:143 >> Upcasting trainable params to float32.
[INFO|2025-09-25 10:48:14] llamafactory.model.adapter:143 >> Fine-tuning method: LoRA
[INFO|2025-09-25 10:48:17] llamafactory.model.loader:143 >> trainable params: 67,108,864 || all params: 32,830,985,216 || trainable%: 0.2044
Detected kernel version 3.10.0, which is below the recommended minimum of 5.5.0; this can cause the process to hang. It is recommended to upgrade the kernel to the minimum version or higher.
No label_names provided for model class `PeftModelForCausalLM`. Since `PeftModel` hides base models input arguments, if label_names is not given, label_names can't be set automatically within `Trainer`. Note that empty label_names list will be used instead.
No label_names provided for model class `PeftModelForCausalLM`. Since `PeftModel` hides base models input arguments, if label_names is not given, label_names can't be set automatically within `Trainer`. Note that empty label_names list will be used instead.
[INFO|trainer.py:748] 2025-09-25 10:48:17,264 >> Using auto half precision backend
[WARNING|trainer.py:783] 2025-09-25 10:48:17,265 >> No label_names provided for model class `PeftModelForCausalLM`. Since `PeftModel` hides base models input arguments, if label_names is not given, label_names can't be set automatically within `Trainer`. Note that empty label_names list will be used instead.
Gradient accumulation steps mismatch: GradientAccumulationPlugin has 1, DeepSpeed config has 16. Using DeepSpeed's value.
[INFO|trainer.py:2414] 2025-09-25 10:48:22,097 >> ***** Running training *****
[INFO|trainer.py:2415] 2025-09-25 10:48:22,097 >>   Num examples = 900
[INFO|trainer.py:2416] 2025-09-25 10:48:22,097 >>   Num Epochs = 5
[INFO|trainer.py:2417] 2025-09-25 10:48:22,097 >>   Instantaneous batch size per device = 1
[INFO|trainer.py:2420] 2025-09-25 10:48:22,097 >>   Total train batch size (w. parallel, distributed & accumulation) = 48
[INFO|trainer.py:2421] 2025-09-25 10:48:22,097 >>   Gradient Accumulation steps = 16
[INFO|trainer.py:2422] 2025-09-25 10:48:22,097 >>   Total optimization steps = 90
[INFO|trainer.py:2423] 2025-09-25 10:48:22,109 >>   Number of trainable parameters = 67,108,864
{'loss': 1.2728, 'grad_norm': 35797.5659507738, 'learning_rate': 0.0002, 'epoch': 0.53}                                                                                 
{'loss': 0.3619, 'grad_norm': 15212.157243468133, 'learning_rate': 0.00019257239692688907, 'epoch': 1.11}                                                               
{'loss': 0.2409, 'grad_norm': 13651.858188539756, 'learning_rate': 0.00017139297345578994, 'epoch': 1.64}                                                               
{'loss': 0.2264, 'grad_norm': 17904.900781629593, 'learning_rate': 0.0001396079766039157, 'epoch': 2.21}                                                                
{'loss': 0.1856, 'grad_norm': 12472.050031971488, 'learning_rate': 0.00010193913317718244, 'epoch': 2.75}                                                               
{'loss': 0.1686, 'grad_norm': 15756.531598038955, 'learning_rate': 6.398222751952899e-05, 'epoch': 3.32}                                                                
{'loss': 0.1477, 'grad_norm': 13608.155789819573, 'learning_rate': 3.137583621312665e-05, 'epoch': 3.85}                                                                
{'loss': 0.1442, 'grad_norm': 13454.03017686522, 'learning_rate': 8.963705903385345e-06, 'epoch': 4.43}                                                                 
{'loss': 0.1277, 'grad_norm': 14498.367908147455, 'learning_rate': 7.520474957699586e-08, 'epoch': 4.96}                                                                
100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 90/90 [37:49<00:00, 24.67s/it][INFO|trainer.py:3984] 2025-09-25 11:26:19,628 >> Saving model checkpoint to /models/lora-ds/sft-train/checkpoint-90
[INFO|configuration_utils.py:691] 2025-09-25 11:26:19,656 >> loading configuration file /models/models/Qwen/Qwen2___5-32B-Instruct/config.json
[INFO|configuration_utils.py:765] 2025-09-25 11:26:19,656 >> Model config Qwen2Config {
  "architectures": [
    "Qwen2ForCausalLM"
  ],
  "attention_dropout": 0.0,
  "bos_token_id": 151643,
  "eos_token_id": 151645,
  "hidden_act": "silu",
  "hidden_size": 5120,
  "initializer_range": 0.02,
  "intermediate_size": 27648,
  "max_position_embeddings": 32768,
  "max_window_layers": 70,
  "model_type": "qwen2",
  "num_attention_heads": 40,
  "num_hidden_layers": 64,
  "num_key_value_heads": 8,
  "rms_norm_eps": 1e-06,
  "rope_scaling": null,
  "rope_theta": 1000000.0,
  "sliding_window": 131072,
  "tie_word_embeddings": false,
  "torch_dtype": "bfloat16",
  "transformers_version": "4.51.1",
  "use_cache": true,
  "use_sliding_window": false,
  "vocab_size": 152064
}

[INFO|tokenization_utils_base.py:2510] 2025-09-25 11:26:19,861 >> tokenizer config file saved in /models/lora-ds/sft-train/checkpoint-90/tokenizer_config.json
[INFO|tokenization_utils_base.py:2519] 2025-09-25 11:26:19,861 >> Special tokens file saved in /models/lora-ds/sft-train/checkpoint-90/special_tokens_map.json
[INFO|trainer.py:2681] 2025-09-25 11:26:22,310 >> 

Training completed. Do not forget to share your model on huggingface.co/models =)


{'train_runtime': 2280.2014, 'train_samples_per_second': 1.974, 'train_steps_per_second': 0.039, 'train_loss': 0.3195456253157722, 'epoch': 4.96}                       
100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 90/90 [38:00<00:00, 25.34s/it]
[INFO|trainer.py:3984] 2025-09-25 11:26:30,281 >> Saving model checkpoint to /models/lora-ds/sft-train
[INFO|configuration_utils.py:691] 2025-09-25 11:26:30,303 >> loading configuration file /models/models/Qwen/Qwen2___5-32B-Instruct/config.json
[INFO|configuration_utils.py:765] 2025-09-25 11:26:30,304 >> Model config Qwen2Config {
  "architectures": [
    "Qwen2ForCausalLM"
  ],
  "attention_dropout": 0.0,
  "bos_token_id": 151643,
  "eos_token_id": 151645,
  "hidden_act": "silu",
  "hidden_size": 5120,
  "initializer_range": 0.02,
  "intermediate_size": 27648,
  "max_position_embeddings": 32768,
  "max_window_layers": 70,
  "model_type": "qwen2",
  "num_attention_heads": 40,
  "num_hidden_layers": 64,
  "num_key_value_heads": 8,
  "rms_norm_eps": 1e-06,
  "rope_scaling": null,
  "rope_theta": 1000000.0,
  "sliding_window": 131072,
  "tie_word_embeddings": false,
  "torch_dtype": "bfloat16",
  "transformers_version": "4.51.1",
  "use_cache": true,
  "use_sliding_window": false,
  "vocab_size": 152064
}

[INFO|tokenization_utils_base.py:2510] 2025-09-25 11:26:30,511 >> tokenizer config file saved in /models/lora-ds/sft-train/tokenizer_config.json
[INFO|tokenization_utils_base.py:2519] 2025-09-25 11:26:30,512 >> Special tokens file saved in /models/lora-ds/sft-train/special_tokens_map.json
***** train metrics *****
  epoch                    =        4.96
  total_flos               = 156995026GF
  train_loss               =      0.3195
  train_runtime            =  0:38:00.20
  train_samples_per_second =       1.974
  train_steps_per_second   =       0.039
Figure saved at: /models/lora-ds/sft-train/training_loss.png
[WARNING|2025-09-25 11:26:30] llamafactory.extras.ploting:148 >> No metric eval_loss to plot.
[WARNING|2025-09-25 11:26:30] llamafactory.extras.ploting:148 >> No metric eval_accuracy to plot.
[INFO|trainer.py:4307] 2025-09-25 11:26:30,899 >> 
***** Running Evaluation *****
[INFO|trainer.py:4309] 2025-09-25 11:26:30,899 >>   Num examples = 100
[INFO|trainer.py:4312] 2025-09-25 11:26:30,899 >>   Batch size = 1
100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 34/34 [00:17<00:00,  1.98it/s]
***** eval metrics *****
  epoch                   =       4.96
  eval_loss               =     0.1853
  eval_runtime            = 0:00:17.75
  eval_samples_per_second =      5.631
  eval_steps_per_second   =      1.915
[INFO|modelcard.py:450] 2025-09-25 11:26:48,655 >> Dropping the following result as it does not have all the necessary fields:
{'task': {'name': 'Causal Language Modeling', 'type': 'text-generation'}}




|   1  Tesla V100S-PCIE-32GB          Off |   00000000:00:07.0 Off |                    0 |
| N/A   24C    P0             24W /  250W |       6MiB /  32768MiB |      0%      Default |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+
|   2  Tesla V100S-PCIE-32GB          Off |   00000000:00:08.0 Off |                    0 |
| N/A   28C    P0             37W /  250W |    2174MiB /  32768MiB |      0%      Default |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+
|   3  Tesla V100S-PCIE-32GB          Off |   00000000:00:09.0 Off |                    0 |
| N/A   27C    P0             36W /  250W |    1718MiB /  32768MiB |      0%      Default |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+


df_3的情况，没有使用offload。
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+
|   1  Tesla V100S-PCIE-32GB          Off |   00000000:00:07.0 Off |                    0 |
| N/A   42C    P0            121W /  250W |   20604MiB /  32768MiB |    100%      Default |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+
|   2  Tesla V100S-PCIE-32GB          Off |   00000000:00:08.0 Off |                    0 |
| N/A   44C    P0            108W /  250W |   20368MiB /  32768MiB |    100%      Default |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+
|   3  Tesla V100S-PCIE-32GB          Off |   00000000:00:09.0 Off |                    0 |
| N/A   41C    P0            154W /  250W |   19912MiB /  32768MiB |    100%      Default |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+


杭州 | 歧视安徽人 | Region | hate [END]<|im_end|>

[INFO|configuration_utils.py:691] 2025-09-27 12:49:02,158 >> loading configuration file /models/models/Qwen/Qwen2___5-32B-Instruct/config.json
[INFO|configuration_utils.py:765] 2025-09-27 12:49:02,159 >> Model config Qwen2Config {
  "architectures": [
    "Qwen2ForCausalLM"
  ],
  "attention_dropout": 0.0,
  "bos_token_id": 151643,
  "eos_token_id": 151645,
  "hidden_act": "silu",
  "hidden_size": 5120,
  "initializer_range": 0.02,
  "intermediate_size": 27648,
  "max_position_embeddings": 32768,
  "max_window_layers": 70,
  "model_type": "qwen2",
  "num_attention_heads": 40,
  "num_hidden_layers": 64,
  "num_key_value_heads": 8,
  "rms_norm_eps": 1e-06,
  "rope_scaling": null,
  "rope_theta": 1000000.0,
  "sliding_window": 131072,
  "tie_word_embeddings": false,
  "torch_dtype": "bfloat16",
  "transformers_version": "4.51.1",
  "use_cache": true,
  "use_sliding_window": false,
  "vocab_size": 152064
}

[INFO|2025-09-27 12:49:02] llamafactory.model.model_utils.quantization:143 >> Quantizing model to 4 bit with bitsandbytes.
[INFO|2025-09-27 12:49:02] llamafactory.model.model_utils.kv_cache:143 >> KV cache is disabled during training.
[INFO|quantizer_bnb_4bit.py:279] 2025-09-27 12:49:03,162 >> The device_map was not initialized. Setting device_map to {'': 0}. If you want to use the model for inference, please set device_map ='auto' 
[INFO|modeling_utils.py:1121] 2025-09-27 12:49:03,163 >> loading weights file /models/models/Qwen/Qwen2___5-32B-Instruct/model.safetensors.index.json
[INFO|modeling_utils.py:2167] 2025-09-27 12:49:03,163 >> Instantiating Qwen2ForCausalLM model under default dtype torch.float16.
[INFO|configuration_utils.py:1142] 2025-09-27 12:49:03,169 >> Generate config GenerationConfig {
  "bos_token_id": 151643,
  "eos_token_id": 151645,
  "use_cache": false
}

[WARNING|logging.py:328] 2025-09-27 12:49:03,171 >> Sliding Window Attention is enabled but not implemented for `sdpa`; unexpected results may be encountered.
Sliding Window Attention is enabled but not implemented for `sdpa`; unexpected results may be encountered.
Sliding Window Attention is enabled but not implemented for `sdpa`; unexpected results may be encountered.
Loading checkpoint shards: 100%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 17/17 [02:11<00:00,  7.72s/it]
Loading checkpoint shards: 100%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 17/17 [02:11<00:00,  7.72s/it]
Loading checkpoint shards: 100%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 17/17 [02:11<00:00,  7.74s/it]
[INFO|modeling_utils.py:4930] 2025-09-27 12:51:15,493 >> All model checkpoint weights were used when initializing Qwen2ForCausalLM.

[INFO|modeling_utils.py:4938] 2025-09-27 12:51:15,493 >> All the weights of Qwen2ForCausalLM were initialized from the model checkpoint at /models/models/Qwen/Qwen2___5-32B-Instruct.
If your task is similar to the task the model of the checkpoint was trained on, you can already use Qwen2ForCausalLM for predictions without further training.
[INFO|configuration_utils.py:1095] 2025-09-27 12:51:15,498 >> loading configuration file /models/models/Qwen/Qwen2___5-32B-Instruct/generation_config.json
[INFO|configuration_utils.py:1142] 2025-09-27 12:51:15,499 >> Generate config GenerationConfig {
  "bos_token_id": 151643,
  "do_sample": true,
  "eos_token_id": [
    151645,
    151643
  ],
  "pad_token_id": 151643,
  "repetition_penalty": 1.05,
  "temperature": 0.7,
  "top_k": 20,
  "top_p": 0.8
}

[INFO|2025-09-27 12:51:15] llamafactory.model.model_utils.checkpointing:143 >> Gradient checkpointing enabled.
[INFO|2025-09-27 12:51:15] llamafactory.model.model_utils.attention:143 >> Using torch SDPA for faster training and inference.
[INFO|2025-09-27 12:51:15] llamafactory.model.adapter:143 >> Upcasting trainable params to float32.
[INFO|2025-09-27 12:51:15] llamafactory.model.adapter:143 >> Fine-tuning method: LoRA
[INFO|2025-09-27 12:51:16] llamafactory.model.loader:143 >> trainable params: 67,108,864 || all params: 32,830,985,216 || trainable%: 0.2044
Detected kernel version 3.10.0, which is below the recommended minimum of 5.5.0; this can cause the process to hang. It is recommended to upgrade the kernel to the minimum version or higher.
No label_names provided for model class `PeftModelForCausalLM`. Since `PeftModel` hides base models input arguments, if label_names is not given, label_names can't be set automatically within `Trainer`. Note that empty label_names list will be used instead.
No label_names provided for model class `PeftModelForCausalLM`. Since `PeftModel` hides base models input arguments, if label_names is not given, label_names can't be set automatically within `Trainer`. Note that empty label_names list will be used instead.
[INFO|trainer.py:748] 2025-09-27 12:51:17,002 >> Using auto half precision backend
[WARNING|trainer.py:783] 2025-09-27 12:51:17,003 >> No label_names provided for model class `PeftModelForCausalLM`. Since `PeftModel` hides base models input arguments, if label_names is not given, label_names can't be set automatically within `Trainer`. Note that empty label_names list will be used instead.
Parameter Offload - Persistent parameters statistics: param_count = 1025, numel = 25760768
[INFO|trainer.py:2414] 2025-09-27 12:51:33,571 >> ***** Running training *****
[INFO|trainer.py:2415] 2025-09-27 12:51:33,571 >>   Num examples = 900
[INFO|trainer.py:2416] 2025-09-27 12:51:33,571 >>   Num Epochs = 5
[INFO|trainer.py:2417] 2025-09-27 12:51:33,571 >>   Instantaneous batch size per device = 1
[INFO|trainer.py:2420] 2025-09-27 12:51:33,571 >>   Total train batch size (w. parallel, distributed & accumulation) = 48
[INFO|trainer.py:2421] 2025-09-27 12:51:33,571 >>   Gradient Accumulation steps = 16
[INFO|trainer.py:2422] 2025-09-27 12:51:33,572 >>   Total optimization steps = 90
[INFO|trainer.py:2423] 2025-09-27 12:51:33,581 >>   Number of trainable parameters = 67,108,864
{'loss': 1.2547, 'grad_norm': 0.5467759556268874, 'learning_rate': 0.0002, 'epoch': 0.53}                                                                                                                                                                                             
{'loss': 0.358, 'grad_norm': 0.21645820909240296, 'learning_rate': 0.00019257239692688907, 'epoch': 1.11}                                                                                                                                                                             
{'loss': 0.2401, 'grad_norm': 0.19795105089565687, 'learning_rate': 0.00017139297345578994, 'epoch': 1.64}                                                                                                                                                                            
{'loss': 0.2252, 'grad_norm': 0.20050297246155305, 'learning_rate': 0.0001396079766039157, 'epoch': 2.21}                                                                                                                                                                             
{'loss': 0.1855, 'grad_norm': 0.22585626805201975, 'learning_rate': 0.00010193913317718244, 'epoch': 2.75}                                                                                                                                                                            
{'loss': 0.1678, 'grad_norm': 0.18963302759860914, 'learning_rate': 6.398222751952899e-05, 'epoch': 3.32}                                                                                                                                                                             
{'loss': 0.1481, 'grad_norm': 0.2227828440830591, 'learning_rate': 3.137583621312665e-05, 'epoch': 3.85}                                                                                                                                                                              
{'loss': 0.1447, 'grad_norm': 0.20504717497433017, 'learning_rate': 8.963705903385345e-06, 'epoch': 4.43}                                                                                                                                                                             
{'loss': 0.1284, 'grad_norm': 0.22275514566701202, 'learning_rate': 7.520474957699586e-08, 'epoch': 4.96}                                                                                                                                                                             
100%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 90/90 [3:05:13<00:00, 121.96s/it][INFO|trainer.py:3984] 2025-09-27 15:57:01,394 >> Saving model checkpoint to /models/lora-ds/sft-train/checkpoint-90
/root/miniconda3/lib/python3.11/site-packages/peft/utils/save_and_load.py:195: UserWarning: Could not find a config file in /models/models/Qwen/Qwen2___5-32B-Instruct - will assume that the vocabulary was not modified.
  warnings.warn(
[INFO|tokenization_utils_base.py:2510] 2025-09-27 15:57:01,836 >> tokenizer config file saved in /models/lora-ds/sft-train/checkpoint-90/tokenizer_config.json
[INFO|tokenization_utils_base.py:2519] 2025-09-27 15:57:01,836 >> Special tokens file saved in /models/lora-ds/sft-train/checkpoint-90/special_tokens_map.json
[INFO|trainer.py:2681] 2025-09-27 15:57:04,038 >> 

Training completed. Do not forget to share your model on huggingface.co/models =)


{'train_runtime': 11130.4571, 'train_samples_per_second': 0.404, 'train_steps_per_second': 0.008, 'train_loss': 0.3169453846083747, 'epoch': 4.96}                                                                                                                                    
100%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 90/90 [3:05:30<00:00, 123.67s/it]
[INFO|trainer.py:3984] 2025-09-27 15:57:18,671 >> Saving model checkpoint to /models/lora-ds/sft-train
/root/miniconda3/lib/python3.11/site-packages/peft/utils/save_and_load.py:195: UserWarning: Could not find a config file in /models/models/Qwen/Qwen2___5-32B-Instruct - will assume that the vocabulary was not modified.
  warnings.warn(
[INFO|tokenization_utils_base.py:2510] 2025-09-27 15:57:19,090 >> tokenizer config file saved in /models/lora-ds/sft-train/tokenizer_config.json
[INFO|tokenization_utils_base.py:2519] 2025-09-27 15:57:19,090 >> Special tokens file saved in /models/lora-ds/sft-train/special_tokens_map.json
***** train metrics *****
  epoch                    =       4.96
  total_flos               =   126096GF
  train_loss               =     0.3169
  train_runtime            = 3:05:30.45
  train_samples_per_second =      0.404
  train_steps_per_second   =      0.008
Figure saved at: /models/lora-ds/sft-train/training_loss.png
[WARNING|2025-09-27 15:57:19] llamafactory.extras.ploting:148 >> No metric eval_loss to plot.
[WARNING|2025-09-27 15:57:19] llamafactory.extras.ploting:148 >> No metric eval_accuracy to plot.
[INFO|trainer.py:4307] 2025-09-27 15:57:19,751 >> 
***** Running Evaluation *****
[INFO|trainer.py:4309] 2025-09-27 15:57:19,751 >>   Num examples = 100
[INFO|trainer.py:4312] 2025-09-27 15:57:19,751 >>   Batch size = 1
100%|█████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 34/34 [02:29<00:00,  4.40s/it]
***** eval metrics *****
  epoch                   =       4.96
  eval_loss               =     0.1854
  eval_runtime            = 0:02:33.97
  eval_samples_per_second =      0.649
  eval_steps_per_second   =      0.221
[INFO|modelcard.py:450] 2025-09-27 15:59:53,735 >> Dropping the following result as it does not have all the necessary fields:
{'task': {'name': 'Causal Language Modeling', 'type': 'text-generation'}}