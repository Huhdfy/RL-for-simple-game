---
name: documentation_helper
description: Create clear, structured markdown documentation, tutorials, and cheat sheets to help the user understand code or learn new concepts. Supports Mermaid diagrams.
---

# Documentation Helper

Use this skill when the user asks for explanations of code, requests tutorials, needs cheat sheets, or wants documentation generated for the project.

## 1. Preparation

1.  **Understand the Goal**: Is this a code analysis, a step-by-step tutorial, or a quick reference?
2.  **Gather Context**:
    -   If analyzing code: Use `view_file` to read the relevant source files.
    -   If writing a tutorial: Research the topic or read related project files to ensure accuracy.
3.  **Target Location**:
    -   Default directory: `[Project Root]/Doc/`
    -   Create the directory if it doesn't exist.
    -   Filename convention: `Topic_Type.md` (e.g., `DQN_Architecture_Analysis.md`, `Python_Dataclasses_Tutorial.md`).

## 2. Doc Type Templates

Choose the appropriate structure based on the request:

### A. Code Analysis / Walkthrough
*Best for: Understanding how a specific module or the entire project works.*

-   **Title**: Clear and descriptive (e.g., "Deep Q-Network Agent Architecture").
-   **Overview**: High-level summary of what this code does.
-   **Visual Architecture (Mermaid)**:
    -   Use `graph TD` for structure, `sequenceDiagram` for logic flow, or `classDiagram` for class relationships.
    -   Explain relationships between classes/files.
-   **Start-to-End Flow**: Explain the main execution path (Entry point -> Logic -> Output).
-   **Key Components**:
    -   Break down important classes/functions.
    -   Explain *why* it was written this way (design decisions).
-   **Complexity Highlight**: Point out tricky parts (recursion, concurrency, math) with extra explanation.

### B. Tutorial / Learning Guide
*Best for: Learning a new concept or how to use the system.*

-   **Title**: "How to X" or "Understanding Y".
-   **Goal**: What will the user be able to do/understand after reading?
-   **Prerequisites**: What do they need to know/install first?
-   **Step-by-Step Guide**:
    -   Use numbered lists.
    -   Include code snippets for every step.
    -   Explain *what* the code does, not just *that* it works.
-   **Verification**: How to check if it works (e.g., "Run python test.py").

### C. Cheat Sheet / Reference
*Best for: Quick lookups during development.*

-   **Title**: "X Reference" or "X Cheat Sheet".
-   **Key Concepts**: 1-sentence definitions.
-   **Common Snippets**: The most frequently used code patterns.
-   **Troubleshooting**: Common errors and how to fix them.

## 3. Writing Guidelines

-   **Visuals First**: If a logic flow is complex, ALWAYS try to summarize it with a Mermaid diagram.
-   **Cross-Link**: Link to actual files in the codebase using relative paths (e.g., `[model.py](../src/model.py)`).
    -   Use bolding for key terms.
    -   Use Simplified Chinese for file name and content.

## 4. Execution Steps

1.  Analyze the request and source material.
2.  Draft the content structure in your head (or scratchpad).
3.  **Check if `Doc/` exists**: If not, create it.
4.  **Write the file**: Use `write_to_file`.
5.  **Notify User**: Tell them where the file was saved and give a brief summary.
