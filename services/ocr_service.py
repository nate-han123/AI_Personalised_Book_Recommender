"""
OCR Service - Extract book titles from images using EasyOCR
============================================================

This service handles:
1. Loading images from file
2. Using EasyOCR to detect text in images
3. Cleaning and processing detected text
4. Extracting potential book titles

EasyOCR runs locally on your computer - 100% FREE!
"""

import easyocr
from PIL import Image
from typing import List, Optional, Dict
import os
import book_service
from book_service import BookService


class OCRService:
    """Handles text extraction from images using OCR"""
    
    def __init__(self):
        """
        Initialize the OCR service
        
        First time will download the OCR model (~100MB)
        Subsequent runs will use cached model
        """
        print("📥 Loading EasyOCR model (first time takes ~30 seconds)...")
        
        # Initialize EasyOCR with English language
        # gpu=False means it runs on CPU (works on any computer)
        self.reader = easyocr.Reader(['en'], gpu=False)
        
        # Initialize BookService for validating titles
        self.book_service = BookService()
        
        print("✅ OCR model loaded!\n")
    
    def extract_text_from_image(self, image_path: str) -> List[str]:
        """
        Extract all text from an image
        
        Args:
            image_path: Path to the image file
            
        Returns:
            List of detected text strings
        """
        if not os.path.exists(image_path):
            print(f"❌ Image not found: {image_path}")
            return []
        
        try:
            print(f"🔍 Analyzing image: {image_path}...")
            
            # Read text from image
            # result is a list of: [bbox, text, confidence]
            results = self.reader.readtext(image_path)
            
            # Extract just the text (ignore bounding boxes and confidence)
            detected_texts = [result[1] for result in results]
            
            print(f"✅ Detected {len(detected_texts)} text elements")
            
            return detected_texts
            
        except Exception as e:
            print(f"❌ Error processing image: {e}")
            return []
    
    def extract_book_titles(self, image_path: str) -> List[str]:
        """
        Extract and VALIDATE book titles from an image
        
        This is the MAIN function for your app!
        
        Strategy:
        1. OCR extracts all text from image
        2. Quick filter to remove obvious junk (prices, very short text)
        3. Validate each remaining text with Google Books API
        4. Return only validated real book titles
        
        Args:
            image_path: Path to image of books
            
        Returns:
            List of VALIDATED book titles
        """
        print(f"\n{'='*70}")
        print("📸 EXTRACTING BOOK TITLES FROM IMAGE")
        print(f"{'='*70}\n")
        
        # Step 1: Extract all text from image using OCR
        detected_texts = self.extract_text_from_image(image_path)
        
        if not detected_texts:
            print("❌ No text detected in image")
            return []
        
        print(f"✅ OCR detected {len(detected_texts)} text elements\n")
        
        # Step 2: Quick filter - remove obvious non-titles
        filtered_texts = self._quick_filter(detected_texts)
        
        print(f"🔍 After quick filter: {len(filtered_texts)} potential titles")
        print(f"   Candidates: {filtered_texts}\n")
        
        # Step 3: Validate each text with Google Books API
        print("🌐 Validating with Google Books API...\n")
        validated_titles = self._validate_titles(filtered_texts)
        
        print(f"\n{'='*70}")
        print(f"✅ FOUND {len(validated_titles)} VALID BOOK TITLES!")
        print(f"{'='*70}")
        for i, title in enumerate(validated_titles, 1):
            print(f"   {i}. {title}")
        print(f"{'='*70}\n")
        
        return validated_titles
    
    def _quick_filter(self, texts: List[str]) -> List[str]:
        """
        Quick filter to remove obvious non-book-title text
        
        This is FAST filtering before we hit the API
        
        Remove:
        - Very short text (< 2 chars)
        - Text with currency symbols
        - Common junk words
        - Very long text (> 100 chars, likely descriptions)
        """
        filtered = []
        
        # Junk words to skip
        junk_words = ['by', 'edition', 'revised', 'sale', 'off', 'new', 'bestseller']
        
        for text in texts:
            cleaned = text.strip()
            
            # Skip very short
            if len(cleaned) < 2:
                continue
            
            # Skip very long (likely descriptions, not titles)
            if len(cleaned) > 100:
                continue
            
            # Skip if contains currency symbols
            if any(symbol in cleaned for symbol in ['$', '€', '£', '¥']):
                continue
            
            # Skip common junk words (when they appear alone)
            if cleaned.lower() in junk_words:
                continue
            
            # Skip if it's pure numbers and very short (page numbers)
            if cleaned.isdigit() and len(cleaned) <= 2:
                continue
            
            # Passed the quick filters!
            if cleaned not in filtered:
                filtered.append(cleaned)
        
        return filtered
    
    def _validate_titles(self, texts: List[str]) -> List[str]:
        """
        Validate potential titles with Google Books API
        
        This is the SMART part - we ask Google if each text is a real book!
        
        Args:
            texts: List of potential book titles
            
        Returns:
            List of VALIDATED book titles (confirmed to exist)
        """
        validated_titles = []
        
        for text in texts:
            print(f"   Checking: '{text}'...", end=" ")
            
            # Try to find this book on Google Books
            book_metadata = self.book_service.search_book(text)
            
            if book_metadata:
                # Found a book! Use the FULL title from Google
                full_title = book_metadata['title']
                print(f"✅ Valid! → '{full_title}'")
                
                # Avoid duplicates
                if full_title not in validated_titles:
                    validated_titles.append(full_title)
            else:
                print(f"❌ Not found")
        
        return validated_titles
    
    def extract_with_confidence(self, image_path: str) -> List[tuple]:
        """
        Extract text with confidence scores
        
        Useful for debugging or filtering low-confidence results
        
        Args:
            image_path: Path to image
            
        Returns:
            List of tuples: (text, confidence_score)
        """
        if not os.path.exists(image_path):
            print(f"❌ Image not found: {image_path}")
            return []
        
        try:
            results = self.reader.readtext(image_path)
            
            # Extract text and confidence
            text_with_confidence = [
                (result[1], result[2]) 
                for result in results
            ]
            
            return text_with_confidence
            
        except Exception as e:
            print(f"❌ Error: {e}")
            return []
    
    def get_image_info(self, image_path: str) -> dict:
        """
        Get information about an image
        
        Useful for debugging and understanding image quality
        """
        try:
            img = Image.open(image_path)
            
            return {
                'size': img.size,
                'format': img.format,
                'mode': img.mode,
                'width': img.width,
                'height': img.height
            }
        except Exception as e:
            print(f"❌ Error reading image: {e}")
            return {}


# ============================================================================
# TESTING
# ============================================================================

if __name__ == "__main__":
    """
    Test the OCR service
    
    Usage: python services/ocr_service.py
    
    Note: You'll need to provide a test image!
    """
    print("="*70)
    print("📸 TESTING OCR SERVICE")
    print("="*70)
    print()
    
    # Create service
    service = OCRService()
    
    # Instructions for testing
    print("📝 TO TEST THIS SERVICE:")
    print()
    print("1. Find an image of books (book cover, bookshelf, etc.)")
    print("2. Save it as 'test_image.jpg' in the Book_Fest folder")
    print("3. Run this script again")
    print()
    
    # Check if test image exists
    test_image = "test_image.jpg"
    
    if os.path.exists(test_image):
        print(f"✅ Found test image: {test_image}\n")
        
        # Get image info
        print("📊 Image Information:")
        info = service.get_image_info(test_image)
        for key, value in info.items():
            print(f"   {key}: {value}")
        print()
        
        # Extract text with confidence
        print("🔍 Extracting text with confidence scores...")
        results = service.extract_with_confidence(test_image)
        
        print(f"\n📋 Raw OCR Results ({len(results)} items):")
        for text, confidence in results:
            print(f"   '{text}' (confidence: {confidence:.2%})")
        print()
        
        # Extract book titles
        print("="*70)
        print("📚 EXTRACTING BOOK TITLES...")
        print("="*70)
        book_titles = service.extract_book_titles(test_image)
        
        if book_titles:
            print(f"✅ SUCCESS! Found {len(book_titles)} books!")
        
        else:
            print("⚠️ No book titles detected. Try a clearer image!")
        
    else:
        print(f"⚠️ Test image not found: {test_image}")
        print()
        print("💡 TIPS FOR GOOD RESULTS:")
        print("   - Use clear, well-lit photos")
        print("   - Book titles should be readable")
        print("   - Avoid blurry or dark images")
        print("   - Front-facing book covers work best")

