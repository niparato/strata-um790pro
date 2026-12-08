# Draft vocabulary: draft_ja_32k.bin

`draft_ja_32k.bin` limits the MTP draft head to 32,768 token ids: little-endian int32, ascending, no id twice
(sha256 `15c9e4a4e61a2445fc3f9bdf21b28e430b517b4e4e02f98d668e897af80ab8bd`). It was made on 2026-12-02 for the
tokenizer that Qwen3.8-Flash-Next and Qwen4-35B-A3B share (same `vocab.json` and `merges.txt`).

How it was made: the tokens of the texts below were counted per kind of text (Japanese answers, Japanese technical
writing, web, Wikipedia, dialogue, news, code in five languages, JSON, Markdown, shell, tool calls, numbers), the counts
were mixed with fixed weights per kind, and the most likely ids were kept. Always kept, whatever the counts: the 256
byte tokens, special/chat/tool-call/thinking markers, kana, the Joyo kanji (or their pieces), Japanese punctuation and
full-width forms, emoji and symbols, and whitespace runs (3,013 ids together). Only token counts were used; no text of
these sources is in this repository. Sources marked "held out" were never counted: they only measured how much of
unseen text the vocabulary covers (98.9 % of the tokens of held-out Japanese model answers for the 32k size).

Tokenizer: https://huggingface.co/Qwen/Qwen3.8-Flash-Next (tokenizer.json, Qwen Community License 1.0).
Joyo kanji: kJoyoKanji of Unihan 16.0.0 (Unicode License v3).

| source | used for | kinds | tokens counted | tokens held out | licence | where |
|---|---|---|---:|---:|---|---|
| flashnext | counted, 1 document in 10 held out | code_cpp, code_cs, code_js, code_py, code_sh, en_answer, en_think, ja_answer, json, markdown, math | 178,912,577 | 19,062,536 | Qwen Community License 1.0 (model output); prompts Apache-2.0 | https://huggingface.co/datasets/yasutoshi-lab/qwen3.8-flash-next-self-distillation/resolve/3eaf695874aac1766fb9b094ce1910eb3f98c03c/data/train-{:05d}-of-00008.parquet |
| ja_sft_60k | counted | ja_answer | 4,053,596 | 0 | Apache-2.0 | https://huggingface.co/datasets/OysterCoreAI/SFT-General-Japanese-60K/resolve/fdab76b7d780806e98bd1006a06c7444bb8e936a/data/train-{:05d}-of-00012.jsonl |
| qwen38_27b_ja | held out | ja_answer | 0 | 8,344,720 | Apache-2.0 | https://huggingface.co/datasets/Takenoko12345678/Japanese-SFT-Qwen3.8-27B-10K/resolve/464c4f50bd3c2b25082dd76d55122df4df3ea30f/train.jsonl |
| jp_coding | counted | code_cpp, code_cs, code_js, code_py, code_sh, ja_tech, json | 8,471,837 | 0 | Apache-2.0 | https://huggingface.co/datasets/Aratako/Synthetic-JP-EN-Coding-Dataset-801k/resolve/9a4bbe5ee813ef51b0c03149a75dd06fbfc48d38/data/train-{:05d}-of-00013.parquet |
| mdn_ja | counted | ja_tech | 3,687,073 | 0 | CC-BY-SA-2.5 (code samples CC0-1.0) | https://github.com/mdn/translated-content@e367bd14096f629f273ad75aac98e9d0affc64eb |
| react_ja | counted | ja_tech | 902,174 | 0 | CC-BY-4.0 | https://github.com/reactjs/ja.react.dev@d58449a339c0e06fb735380d321c4d2164471033 |
| python_docs_ja | held out | ja_tech | 0 | 110,246 | PSF-2.0 | https://github.com/python/python-docs-ja@070bc12cd8a0f0a7ce276e89ce8b6b5f50279e5e |
| fineweb2_ja | counted, 1 document in 10 held out | ja_web, numbers | 21,030,037 | 2,280,605 | ODC-By-1.0 | https://huggingface.co/datasets/HuggingFaceFW/fineweb-2/resolve/af9c13333eb981300149d5ca60a8e9d659b276b9/data/jpn_Jpan/test/000_00000.parquet |
| wiki_ja | counted | ja_wiki | 12,272,698 | 0 | CC-BY-SA-3.0 | https://huggingface.co/datasets/wikimedia/wikipedia/resolve/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.ja/train-00003-of-00015.parquet |
| wiki_ja_test | held out | ja_wiki | 0 | 2,096,230 | CC-BY-SA-3.0 | https://huggingface.co/datasets/wikimedia/wikipedia/resolve/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.ja/train-00009-of-00015.parquet |
| jmultiwoz | counted, 1 document in 10 held out | ja_talk | 459,959 | 46,275 | CC-BY-SA-4.0 | https://github.com/nu-dialogue/jmultiwoz@a78dd334b907e12318b76bb23d0a9ed1498b8d15 |
| oasst2_ja | counted, 1 document in 10 held out | ja_talk | 3,112,209 | 285,301 | Apache-2.0 | https://huggingface.co/datasets/llm-jp/oasst2-33k-ja/resolve/df6f564ceaa48d3435a200f9f926aa9ab71768a9/oasst2-33k-ja.jsonl |
| persona_chat_ja | counted | ja_talk | 3,652,733 | 0 | CC-BY-SA-4.0 | https://github.com/nu-dialogue/real-persona-chat@28d0b6b3865b29cabc26c230a2db37cdf315e937 |
| wikinews_ja | counted | ja_news | 1,566,252 | 0 | CC-BY-4.0 (older articles CC-BY-2.5) | https://dumps.wikimedia.org/jawikinews/latest/jawikinews-latest-pages-articles.xml.bz2 |
| livedoor_news | held out | ja_news | 0 | 5,086,376 | CC-BY-ND-2.1-JP | https://www.rondhuit.com/download/ldcc-20140209.tar.gz |
| magicoder | counted | code_cpp, code_cs, code_js, code_py, code_sh, json | 2,037,561 | 0 | MIT | https://huggingface.co/datasets/ise-uiuc/Magicoder-OSS-Instruct-75K/resolve/5f839b1f368a76b161028bb9edff055db34022b2/data-oss_instruct-decontaminated.jsonl |
| requests | counted | code_py, markdown | 98,575 | 0 | Apache-2.0 | https://github.com/psf/requests@3c7baaa05ab4aa49cc819ce3a819d260de19c157 |
| flask | counted | code_py, markdown | 140,024 | 0 | BSD-3-Clause | https://github.com/pallets/flask@49943b5a94413a530761350f04e896f76e8d620e |
| fastapi | counted | code_js, code_py, markdown | 267,516 | 0 | MIT | https://github.com/fastapi/fastapi@7249dc22a18a6292dc784876fd2d9853cead2cf7 |
| click | counted | code_py, markdown | 251,209 | 0 | BSD-3-Clause | https://github.com/pallets/click@08b803cf32ceb2ae6a772c62d5da42757a897d44 |
| httpx | counted | code_py, markdown | 99,461 | 0 | BSD-3-Clause | https://github.com/encode/httpx@e347fb5e93b91f7cf63a575f595f33db8d90fe20 |
| nlohmann_json | counted | code_cpp, markdown | 709,433 | 0 | MIT | https://github.com/nlohmann/json@322063822f66533bb81ef8e938fd07e5f6394917 |
| fmt | counted | code_cpp, markdown | 367,237 | 0 | MIT | https://github.com/fmtlib/fmt@50ba042c25e6ba793bf3f4b1d64b644a2f97c87b |
| imgui | counted | code_cpp | 1,372,959 | 0 | MIT | https://github.com/ocornut/imgui@ec37f4e13682894ce2d93e80ca13281e2b5d2e50 |
| spdlog | counted | code_cpp, markdown | 156,863 | 0 | MIT | https://github.com/gabime/spdlog@71ab85cdcde1de4c4ab824305ec8cbde8f30c483 |
| llama_cpp | counted | code_cpp, markdown | 1,219,111 | 0 | MIT | https://github.com/ggml-org/llama.cpp@51b2562cd0db941d14dd58b39ccdd84c3ecd1086 |
| csharp_a | counted | code_cs, markdown | 875,630 | 0 | MIT | three MIT-licensed C# repositories on GitHub |
| newtonsoft | counted | code_cs, markdown | 558,336 | 0 | MIT | https://github.com/JamesNK/Newtonsoft.Json@52fa3aef1f2cadcd3a3f874251eddc98d3efbbaa |
| dapper | counted | code_cs | 226,019 | 0 | Apache-2.0 | https://github.com/DapperLib/Dapper@b5e17f95e19ab8c10d0287bda1c3f16951c20a5f |
| express | counted | code_js, markdown | 153,307 | 0 | MIT | https://github.com/expressjs/express@43fca52d28a422c8be48fd489cbd4f2d6152bab6 |
| vue_core | counted | code_js, markdown | 452,457 | 0 | MIT | https://github.com/vuejs/core@e573941c34cfe073b27ea24a9a427f44279d5e3f |
| vscode_samples | counted | code_js, markdown | 187,947 | 0 | MIT | https://github.com/microsoft/vscode-extension-samples@ea85cf9019d7d777b666445e6988a712096e0cd9 |
| axios | counted | code_js, markdown | 107,838 | 0 | MIT | https://github.com/axios/axios@c3ce6ee3de8fe82bed2141f14846e2722021865a |
| prettier | counted | code_js, markdown | 129,601 | 0 | MIT | https://github.com/prettier/prettier@e097c750569de80b350e0a51fc7e394e27401753 |
| nvm | counted | code_sh, markdown | 115,469 | 0 | MIT | https://github.com/nvm-sh/nvm@94887140eb439a8bab0a5aaa56ba5e5b389fbe23 |
| ohmyzsh | counted | code_sh, markdown | 503,016 | 0 | MIT | https://github.com/ohmyzsh/ohmyzsh@f8277e5043302a15094bedffcaca48e497fbcbac |
| bats | counted | code_sh, markdown | 93,601 | 0 | MIT | https://github.com/bats-core/bats-core@e3175e2f39ef170dccdee3f7a4e404e82a5fd4f7 |
| bash_bible | counted | code_sh | 15,299 | 0 | MIT | https://github.com/dylanaraps/pure-bash-bible@8c19d0b482b04d8d50fb72b4c5148b41ce605c6d |
| wiki_en | counted, 1 document in 10 held out | en_wiki | 5,318,572 | 548,042 | CC-BY-SA-3.0 | https://huggingface.co/datasets/wikimedia/wikipedia/resolve/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.en/train-00020-of-00041.parquet |
| hermes_calls | counted | toolcall | 529,563 | 0 | Apache-2.0 | https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1/resolve/dae3e1d28cfbcf4b915c04ea1e072030529b4bda/func-calling.json |
| openhands_calls | counted | toolcall | 17,976,345 | 0 | CC-BY-4.0 | https://huggingface.co/datasets/nebius/SWE-rebench-openhands-trajectories/resolve/35455389ab51bf5e2306bfd436ef72d0f98bf882/trajectories.parquet |
| flashnext_agents | held out | toolcall | 0 | 594,586 | ODbL-1.0 (model output) | https://huggingface.co/datasets/Vemloir/Qwen3.8-Flash-Next-traces/resolve/26fdf6eddae7400faed7e87ac3bf60bf38b9bc9e/agents/data.jsonl |
| hermes_json | counted | json | 205,815 | 0 | Apache-2.0 | https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1/resolve/dae3e1d28cfbcf4b915c04ea1e072030529b4bda/json-mode-agentic.json |
| schemastore | counted | json | 2,779,257 | 0 | Apache-2.0 | https://github.com/SchemaStore/schemastore@74d960e72a75cd331f25a6ba842ad232677b2d85 |
| qwen38_27b_terminal | counted, 1 document in 10 held out | shell | 4,474,312 | 420,867 | Apache-2.0 | https://huggingface.co/datasets/ukisai/Qwen3.8-27B-multi-turn-agent-sft/resolve/fdcb98488ccc07e5da66d9627d75b7d5d13d80cc/qwen38-agent-sft-combined-100pct.parquet |
| tldr | counted, 1 document in 10 held out | shell | 1,162,689 | 116,660 | CC-BY-4.0 | https://github.com/tldr-pages/tldr@9d71783396b6263378cc9b35c2a83cadf563dfeb |
| vega_csv | counted, 1 document in 10 held out | numbers | 3,610,464 | 443,278 | BSD-3-Clause | https://github.com/vega/vega-datasets@192178cf90a83fedccbab80c1f067c29cac6a697 |
| flashnext_chat | held out | code_cpp, code_js, code_py, code_sh, en_answer, en_think, ja_answer, json, markdown | 0 | 1,922,358 | ODbL-1.0 (model output) | https://huggingface.co/datasets/Vemloir/Qwen3.8-Flash-Next-traces/resolve/26fdf6eddae7400faed7e87ac3bf60bf38b9bc9e/chat/data.jsonl |
| qiita | held out | code_cpp, code_cs, code_js, code_py, code_sh, ja_tech, json, markdown, shell | 0 | 6,443,437 | MIT (the set; the articles are their authors') | https://huggingface.co/datasets/OmniAICreator/Qiita-1.07M/resolve/c57aa5eb9b28e4734051e913a8a6c68b8a968618/data/train-{:05d}-of-00052.parquet |
| open2ch | held out | ja_talk | 0 | 1,286,497 | Apache-2.0 | https://huggingface.co/datasets/p1atdev/open2ch/resolve/8a48274854909717f0f9acd1c3400a320f57ba85/livejupiter-cleaned/train-00000-of-00002-90dc1c3691409161.parquet |
| wrime | held out | ja_talk | 0 | 572,823 | CC-BY-NC-ND-4.0 | https://huggingface.co/datasets/mteb/WRIMEClassification/resolve/78cfd586d70d2753fe7080a29dfbc5c278b1d54d/data/train-00000-of-00001.parquet |
| csharp_b | held out | code_cs | 0 | 1,127,725 | MIT | three other MIT-licensed C# repositories on GitHub |
| unitask | held out | code_cs | 0 | 541,601 | MIT | https://github.com/Cysharp/UniTask@a77a1b4a89824fb6df293099de3060daf2a432c1 |
| voicevox_engine | held out | code_py | 0 | 162,979 | LGPL-3.0 | https://github.com/VOICEVOX/voicevox_engine@25515639c94b69d5e60a2de9e6c4286de03ed378 |
| voicevox | held out | code_js | 0 | 355,902 | LGPL-3.0 | https://github.com/VOICEVOX/voicevox@f0ebe27019d09da5498d46e0fa43369fd6577215 |
| sakura | held out | code_cpp | 0 | 532,942 | Zlib | https://github.com/sakura-editor/sakura@640eb7a84b3f89e681c9a3c471088a9e5f80693a |
| siv3d | held out | code_cpp | 0 | 624,103 | MIT | https://github.com/Siv3D/OpenSiv3D@8458f3d8d5b974eeabbc6c3824d4648b48bf0cfa |
| scoop | held out | code_sh | 0 | 132,680 | Unlicense or MIT | https://github.com/ScoopInstaller/Scoop@e6aa3b366bdee8ed138c1e0f7b85192ebdd35d0f |
| vega_lite | held out | json | 0 | 211,987 | BSD-3-Clause | https://github.com/vega/vega-lite@2e892a15c227f72022c2d7c04135e375a1bdae04 |
| awesome_compose | held out | json | 0 | 11,845 | CC0-1.0 | https://github.com/docker/awesome-compose@2fee7d3e736cd8a6576bdbc8ac8b85508b5f5959 |
| made_up_numbers | counted, 1 document in 10 held out | numbers | 68,635 | 7,438 | made by fetch.py | - |
| tabbed | counted | code_cpp, code_cs, code_js | 9,924,026 | 0 | as the texts | the counted C++, C# and JavaScript again, four spaces as one tab |
