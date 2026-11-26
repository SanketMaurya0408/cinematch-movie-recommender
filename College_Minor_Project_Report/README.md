# CineMatch — College Minor Project Documentation Folder

This folder contains everything you need to print, submit, and defend **CineMatch** for your college Minor Project & Viva:

## Files Included
1. **[Minor_Project_Thesis_CineMatch.pdf](Minor_Project_Thesis_CineMatch.pdf)** — Print-ready **14-page** university thesis report (Cover Page, Certificate, Declaration, Acknowledgement, Abstract, TOC, Chapters 1–9, System Architecture SVG Diagram, Formulas, Code Walkthrough, Live Screenshots + Result Tables for **Iron Man**, **The Dark Knight**, and **Spider-Man**, Testing & Deployment, Conclusion, and References).
2. **[Minor_Project_Thesis_CineMatch.html](Minor_Project_Thesis_CineMatch.html)** — Editable HTML source for the thesis.
3. **[Viva_Preparation_Guide.md](Viva_Preparation_Guide.md)** — 2-minute spoken project pitch, live demo sequence, and Top 17 expected viva questions with crisp technical answers.
4. **[Project_Presentation_Outline.md](Project_Presentation_Outline.md)** — Ready-to-use 11-slide PowerPoint blueprint referencing the diagrams, screenshots, and metrics.
5. **`screenshots/`** — High-resolution live captures of your deployed CineMatch UI:
   - `01_iron_man_spotlight.png` & `01_iron_man_recommendations.png`
   - `02_dark_knight_spotlight.png` & `02_dark_knight_recommendations.png`
   - `03_spiderman_spotlight.png` & `03_spiderman_recommendations.png`

## Before Printing / Submitting: Fill Your College Details
Open [Minor_Project_Thesis_CineMatch.html](Minor_Project_Thesis_CineMatch.html) in VS Code, replace the red `[placeholder]` fields (`[YOUR UNIVERSITY / INSTITUTE NAME]`, `[Enter Roll Number]`, `[Prof. / Dr. Faculty Guide Name]`, etc.), and re-export the PDF either by opening the HTML in Chrome/Edge (`Ctrl + P` -> Save as PDF, A4, Margins Default, Uncheck Headers/Footers) or running:

```powershell
& "C:\Program Files\Google\Chrome\Application\chrome.exe" --headless=new --disable-gpu --no-pdf-header-footer --print-to-pdf="College_Minor_Project_Report\Minor_Project_Thesis_CineMatch.pdf" "College_Minor_Project_Report\Minor_Project_Thesis_CineMatch.html"
```
