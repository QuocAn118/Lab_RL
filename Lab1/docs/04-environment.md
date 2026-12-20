# 04. Hướng dẫn: Môi trường CartPole và MountainCar — Nguyễn Quốc An

**Lượt 1 (đã xong).** Quy trình git và quy định chung: [00-README.md](00-README.md).

## Việc cần làm
Khởi tạo `CartPole-v1` và `MountainCar-v0`, in observation space, action space, reward và điều kiện kết thúc episode (mục 2).

## File phải nộp
`pytest.ini`, `src/env_info.py`, `tests/test_env_info.py`, [report/04-environment.md](../report/04-environment.md), dòng của mình trong `11-ai-usage.md`.

## Hàm cần viết
| Hàm | Input | Output |
| --- | --- | --- |
| `get_env_info(name)` | tên môi trường | dict thông số: observation space, action space, reward mỗi bước, điều kiện `terminated`, số bước tối đa |

- Thông số đọc từ chính môi trường, không ghi sẵn trong code.
- Môi trường chưa hỗ trợ thì báo `ValueError`.
- Chạy `python src/env_info.py` phải in được thông số của cả hai môi trường.

## Cần test
Số chiều observation, số action, reward và số bước tối đa; điều kiện kết thúc khi state sát ngưỡng; môi trường chưa hỗ trợ báo lỗi.

## Câu hỏi phải trả lời
1. Observation có bao nhiêu chiều?
2. State space là liên tục hay rời rạc?
3. Action space là rời rạc hay liên tục?
4. Reward được tính như thế nào?
5. Khi nào episode kết thúc?

## Xong khi
Test đạt, chương trình in đủ thông số, báo cáo trả lời đủ 5 câu.
