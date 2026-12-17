# 6. Báo cáo (dạng bài báo khoa học)

| File | Nội dung |
| :-- | :-- |
| `paper_en.tex` | Bài báo tiếng Anh (bản chính), mẫu IEEE Conference |
| `paper_vi.tex` | Bản tiếng Việt, cùng bố cục |
| `slides_vi.tex` | Slide thuyết trình (Beamer, 16:9) |
| `references.bib` | Tài liệu tham khảo dùng chung |
| `figures/make_figures.py` | Vẽ lại hình từ `4.Model_training/results/benchmark_summary.csv` |
| `figures/make_diagnosis_figure.py` | Vẽ hình chẩn đoán một sinh viên (`diagnosis_en`) cho bản tiếng Anh |
| `figures/dashboard*.png` | Ảnh chụp Dashboard dùng trong bài báo và slide |
| `paper_en.pdf`, `paper_vi.pdf` | Bản PDF đã biên dịch của hai bài báo |
| `slides_vi.pptx` | Slide thuyết trình dạng PowerPoint |
| `submission/` | Thành phần bổ sung nộp đồ án: `group_08_members.txt`, `Topic_Summary_EN.docx/.pdf` (≤ 1 trang A4, 13pt), `INSTALL_GUIDE.md`, `paper_en_latex_source.zip` |

## Biên dịch trên Overleaf

1. Nén cả thư mục `6.Report` thành file `.zip`.
2. Overleaf → **New Project → Upload Project** → chọn file zip.
3. **Menu → Compiler: pdfLaTeX**; **Main document**: chọn `paper_en.tex`, `paper_vi.tex` hoặc `slides_vi.tex` tùy bản cần xuất.
4. Bấm **Recompile**, sau đó tải PDF.

## Cập nhật hình khi kết quả thay đổi

```bash
python 6.Report/figures/make_figures.py
```

Số liệu trong các bảng lấy từ `4.Model_training/reports/` (`experimental_results.md`, `temporal_holdout.md`). Nếu chạy lại benchmark, cần cập nhật các bảng trong file `.tex` tương ứng.
