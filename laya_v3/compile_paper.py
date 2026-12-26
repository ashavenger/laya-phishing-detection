import os
import sys
import typst

def compile_academic_paper():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    input_typ = os.path.join(base_dir, "paper.typ")
    output_pdf = os.path.join(base_dir, "term_paper.pdf")
    
    if not os.path.exists(input_typ):
        print(f"Error: {input_typ} does not exist!")
        sys.exit(1)
        
    print(f"Compiling Typst document: {input_typ} -> {output_pdf}")
    try:
        typst.compile(input_typ, output=output_pdf)
        print("Compilation successful!")
        
        # Verify file size and page count
        if os.path.exists(output_pdf):
            size_bytes = os.path.getsize(output_pdf)
            print(f"Generated PDF: {output_pdf} ({size_bytes / 1024:.1f} KB)")
            
            try:
                import pypdf
                reader = pypdf.PdfReader(output_pdf)
                print(f"Total Pages: {len(reader.pages)}")
            except Exception as e:
                print(f"Note: pypdf inspection skipped: {e}")
                
    except Exception as e:
        print(f"Compilation failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    compile_academic_paper()
