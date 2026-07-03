# import os

# cpu_count = os.cpu_count()
# print(f"你的电脑有 {cpu_count} 个 CPU 核心！")


# pairs = {(b'a', b'b'): 3, (b'c', b'd'): 3}
# best_pair = max(pairs.items(), key=lambda item: (item[1], item[0]))[0]
# print(best_pair)

# import os
# path = r"E:/vscodefiles/cs336/assignment1-basics/cs336_basics/data/TinyStoriesV2-GPT4-train.txt"
# print(os.path.exists(path))

# import os
# data_dir = r"E:/vscodefiles/cs336/assignment1-basics/cs336_basics/data"

# # 列出所有文件，查看真实名称
# files = os.listdir(data_dir)
# print("所有文件:")
# for f in files:
#     print(f"  '{f}'")
#     # 显示文件的完整名称（包括隐藏的扩展名）
#     print(f"    repr: {repr(f)}")


# import pickle

# # 定义文件路径（如果代码和文件在同一目录下，直接写文件名即可）
# merges_path = "cs336/data/tinystories_merges.pkl"
# vocab_path = "cs336/data/tinystories_vocab.pkl"

# def check_pkl_content(file_path, preview_limit=10):
#     print(f"=== 正在读取文件: {file_path} ===")
#     try:
#         with open(file_path, 'rb') as f:
#             data = pickle.load(f)
        
#         # 打印数据的类型
#         print(f"数据类型 (Type): {type(data)}")
        
#         # 根据不同的数据类型，展示部分内容
#         if isinstance(data, dict):
#             print(f"字典大小 (Size): {len(data)}")
#             print(f"前 {preview_limit} 个键值对 (Preview):")
#             # 转换为列表切片展示
#             for i, (k, v) in enumerate(data.items()):
#                 if i >= preview_limit:
#                     break
#                 print(f"  {k}: {v}")
                
#         elif isinstance(data, (list, tuple, set)):
#             data_list = list(data)
#             print(f"元素数量 (Size): {len(data_list)}")
#             print(f"前 {preview_limit} 个元素 (Preview):")
#             for item in data_list[:preview_limit]:
#                 print(f"  {item}")
                
#         else:
#             # 其他类型直接打印（如果不是太大的话）
#             print("内容摘要:")
#             print(str(data)[:500]) # 最多打印500个字符
            
#     except Exception as e:
#         print(f"读取失败，错误信息: {e}")
#     print("\n" + "="*40 + "\n")

# # 查看 tinystories_merges.pkl
# check_pkl_content(merges_path, preview_limit=10)

# # 查看 tinystories_vocab.pkl
# check_pkl_content(vocab_path, preview_limit=10)


