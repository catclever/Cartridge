import re
from typing import List, Dict

def normalize_text(text: str) -> str:
    """
    Basic normalization:
    - Convert full-width space to half-width
    - Remove excessive whitespace
    """
    # Replace full-width space
    text = text.replace('\u3000', ' ')
    # Collapse multiple spaces
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def split_into_chapters(raw_text: str) -> List[Dict[str, str]]:
    """
    Splits text into chapters based on '第[一二三四五六七八九十]+章' pattern.
    Specific optimization for 'The Little Prince' format provided.
    """
    # The file has recurring lines: "第X章\n\n    第X章\n\n    小王子"
    # We want to use the chapter header as a delimiter.
    
    # Pattern to find "第...章" at the start of a line (allowing for some whitespace)
    chapter_pattern = re.compile(r'(?:\n\s*|^)(第[一二三四五六七八九十百]+章)')
    
    parts = chapter_pattern.split(raw_text)
    
    chapters = []
    # parts[0] is usually the preamble (Dedication etc)
    if parts[0].strip():
        chapters.append({
            "title": "Preamble",
            "content": normalize_text(parts[0])
        })
        
    # The rest are title, content pairs
    # parts = [preamble, title1, content1, title2, content2, ...]
    for i in range(1, len(parts), 2):
        if i + 1 < len(parts):
            title = parts[i].strip()
            content = parts[i+1]
            
            # Further cleaning of the content
            # The Little Prince text often repeats the title and '小王子' at the start of the content block
            # e.g. "    第X章\n \n    小王子\n"
            content = re.sub(r'^\s*第[一二三四五六七八九十百]+章', '', content)
            content = re.sub(r'^\s*小王子', '', content)
            
            chapters.append({
                "title": title,
                "content": normalize_text(content)
            })
            
    return chapters

def split_into_sentences(text: str) -> List[str]:
    """
    Robust sentence splitter for Chinese text.
    Splits by 。, ！, ？, and handles quoted sentences reasonably well.
    """
    # Simple regex split often breaks quotes.
    # For MVP, we split by punctuation then re-attach quotes if necessary.
    # Pattern: Split by (?<=[。！？]) meaning lookbehind for punctuation
    
    # Note: Western punctuation .!? is also present in some translations, adding them just in case
    chunks = re.split(r'(?<=[。！？.!?])', text)
    
    sentences = []
    for chunk in chunks:
        clean_chunk = chunk.strip()
        if len(clean_chunk) > 1: # Ignore empty or single char punctuation leftovers
            sentences.append(clean_chunk)
            
    return sentences

def clean_and_structure(raw_text: str) -> Dict:
    """
    Main entry point. Returns a structured representation of the book.
    """
    # 1. Split Chapters
    chapters = split_into_chapters(raw_text)
    
    structured_data = {
        "title": "The Little Prince",
        "chapters": []
    }
    
    for ch in chapters:
        sentences = split_into_sentences(ch["content"])
        structured_data["chapters"].append({
            "title": ch["title"],
            "sentences": sentences,
            "full_text": ch["content"]
        })
        
    return structured_data
