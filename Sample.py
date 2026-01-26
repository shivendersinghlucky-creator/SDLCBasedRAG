import copy
import json
import os
import time
from pathlib import Path
from loguru import logger
from mineru.cli.common import convert_pdf_bytes_to_bytes_by_pypdfium2, prepare_env, read_fn
from mineru.data.data_reader_writer import FileBasedDataWriter
from mineru.utils.draw_bbox import draw_layout_bbox, draw_span_bbox
from mineru.utils.engine_utils import get_vlm_engine
from mineru.utils.enum_class import MakeMode
from mineru.backend.vlm.vlm_analyze import doc_analyze as vlm_doc_analyze
from mineru.backend.pipeline.pipeline_analyze import doc_analyze as pipeline_doc_analyze
from mineru.backend.pipeline.pipeline_middle_json_mkcontent import union_make as pipeline_union_make
from mineru.backend.pipeline.model_json_to_middle_json import result_to_middle_json as pipeline_result_to_middle_json
from mineru.backend.vlm.vlm_middle_json_mkcontent import union_make as vlm_union_make
from mineru.backend.hybrid.hybrid_analyze import doc_analyze as hybrid_doc_analyze
from mineru.utils.guess_suffix_or_lang import guess_suffix_by_path

# Configure logging
logger.add("mineru_processing.log", rotation="10 MB", level="INFO")

def do_parse(
    output_dir,
    pdf_file_names: list[str],
    pdf_bytes_list: list[bytes],
    p_lang_list: list[str],
    backend="hybrid-auto-engine",
    parse_method="auto",
    formula_enable=True,
    table_enable=True,
    server_url=None,
    f_draw_layout_bbox=True,
    f_draw_span_bbox=True,
    f_dump_md=True,
    f_dump_middle_json=True,
    f_dump_model_output=True,
    f_dump_orig_pdf=True,
    f_dump_content_list=True,
    f_make_md_mode=MakeMode.MM_MD,
    start_page_id=0,
    end_page_id=None,
):
    if backend == "pipeline":
        for idx, pdf_bytes in enumerate(pdf_bytes_list):
            new_pdf_bytes = convert_pdf_bytes_to_bytes_by_pypdfium2(pdf_bytes, start_page_id, end_page_id)
            pdf_bytes_list[idx] = new_pdf_bytes
        infer_results, all_image_lists, all_pdf_docs, lang_list, ocr_enabled_list = pipeline_doc_analyze(pdf_bytes_list, p_lang_list, parse_method=parse_method, formula_enable=formula_enable, table_enable=table_enable)
        for idx, model_list in enumerate(infer_results):
            model_json = copy.deepcopy(model_list)
            pdf_file_name = pdf_file_names[idx]
            local_image_dir, local_md_dir = prepare_env(output_dir, pdf_file_name, parse_method)
            image_writer, md_writer = FileBasedDataWriter(local_image_dir), FileBasedDataWriter(local_md_dir)
            images_list = all_image_lists[idx]
            pdf_doc = all_pdf_docs[idx]
            _lang = lang_list[idx]
            _ocr_enable = ocr_enabled_list[idx]
            middle_json = pipeline_result_to_middle_json(model_list, images_list, pdf_doc, image_writer, _lang, _ocr_enable, formula_enable)
            pdf_info = middle_json["pdf_info"]
            pdf_bytes = pdf_bytes_list[idx]
            _process_output(
                pdf_info, pdf_bytes, pdf_file_name, local_md_dir, local_image_dir,
                md_writer, f_draw_layout_bbox, f_draw_span_bbox, f_dump_orig_pdf,
                f_dump_md, f_dump_content_list, f_dump_middle_json, f_dump_model_output,
                f_make_md_mode, middle_json, model_json, is_pipeline=True
            )
    else:
        f_draw_span_bbox = False
        if backend.startswith("vlm-"):
            backend = backend[4:]
            if backend == "auto-engine":
                backend = get_vlm_engine(inference_engine='auto', is_async=False)
            parse_method = "vlm"
            for idx, pdf_bytes in enumerate(pdf_bytes_list):
                pdf_file_name = pdf_file_names[idx]
                pdf_bytes = convert_pdf_bytes_to_bytes_by_pypdfium2(pdf_bytes, start_page_id, end_page_id)
                local_image_dir, local_md_dir = prepare_env(output_dir, pdf_file_name, parse_method)
                image_writer, md_writer = FileBasedDataWriter(local_image_dir), FileBasedDataWriter(local_md_dir)
                middle_json, infer_result = vlm_doc_analyze(pdf_bytes, image_writer=image_writer, backend=backend, server_url=server_url)
                pdf_info = middle_json["pdf_info"]
                _process_output(
                    pdf_info, pdf_bytes, pdf_file_name, local_md_dir, local_image_dir,
                    md_writer, f_draw_layout_bbox, f_draw_span_bbox, f_dump_orig_pdf,
                    f_dump_md, f_dump_content_list, f_dump_middle_json, f_dump_model_output,
                    f_make_md_mode, middle_json, infer_result, is_pipeline=False
                )
        elif backend.startswith("hybrid-"):
            backend = backend[7:]
            if backend == "auto-engine":
                backend = get_vlm_engine(inference_engine='auto', is_async=False)
            parse_method = f"hybrid_{parse_method}"
            for idx, pdf_bytes in enumerate(pdf_bytes_list):
                pdf_file_name = pdf_file_names[idx]
                pdf_bytes = convert_pdf_bytes_to_bytes_by_pypdfium2(pdf_bytes, start_page_id, end_page_id)
                local_image_dir, local_md_dir = prepare_env(output_dir, pdf_file_name, parse_method)
                image_writer, md_writer = FileBasedDataWriter(local_image_dir), FileBasedDataWriter(local_md_dir)
                middle_json, infer_result, _vlm_ocr_enable = hybrid_doc_analyze(
                    pdf_bytes, image_writer=image_writer, backend=backend, parse_method=parse_method,
                    language=p_lang_list[idx], inline_formula_enable=formula_enable, server_url=server_url
                )
                pdf_info = middle_json["pdf_info"]
                _process_output(
                    pdf_info, pdf_bytes, pdf_file_name, local_md_dir, local_image_dir,
                    md_writer, f_draw_layout_bbox, f_draw_span_bbox, f_dump_orig_pdf,
                    f_dump_md, f_dump_content_list, f_dump_middle_json, f_dump_model_output,
                    f_make_md_mode, middle_json, infer_result, is_pipeline=False
                )

def _process_output(
    pdf_info, pdf_bytes, pdf_file_name, local_md_dir, local_image_dir,
    md_writer, f_draw_layout_bbox, f_draw_span_bbox, f_dump_orig_pdf,
    f_dump_md, f_dump_content_list, f_dump_middle_json, f_dump_model_output,
    f_make_md_mode, middle_json, model_output=None, is_pipeline=True
):
    if f_draw_layout_bbox:
        draw_layout_bbox(pdf_info, pdf_bytes, local_md_dir, f"{pdf_file_name}_layout.pdf")
    if f_draw_span_bbox:
        draw_span_bbox(pdf_info, pdf_bytes, local_md_dir, f"{pdf_file_name}_span.pdf")
    if f_dump_orig_pdf:
        md_writer.write(f"{pdf_file_name}_origin.pdf", pdf_bytes)
    image_dir = str(os.path.basename(local_image_dir))
    if f_dump_md:
        make_func = pipeline_union_make if is_pipeline else vlm_union_make
        md_content_str = make_func(pdf_info, f_make_md_mode, image_dir)
        md_writer.write_string(f"{pdf_file_name}.md", md_content_str)
    if f_dump_content_list:
        make_func = pipeline_union_make if is_pipeline else vlm_union_make
        content_list = make_func(pdf_info, MakeMode.CONTENT_LIST, image_dir)
        md_writer.write_string(f"{pdf_file_name}_content_list.json", json.dumps(content_list, ensure_ascii=False, indent=4))
    if f_dump_middle_json:
        md_writer.write_string(f"{pdf_file_name}_middle.json", json.dumps(middle_json, ensure_ascii=False, indent=4))
    if f_dump_model_output and model_output:
        md_writer.write_string(f"{pdf_file_name}_model.json", json.dumps(model_output, ensure_ascii=False, indent=4))

def pdf_parse_example(pdf_path: str, output_dir: str = None, backend: str = "pipeline", lang: str = "en"):
    """
    Executes the process from PDF to JSON and Markdown using the MinerU API.
    Production-ready with performance tracking and optimizations.

    :param pdf_path: Path to the .pdf file
    :param output_dir: Output directory path (optional, defaults to same dir as PDF)
    :param backend: Backend to use (pipeline, vlm-auto-engine, hybrid-auto-engine)
    :param lang: Document language (en, ch, ja, etc.)
    :return: Dictionary with processing results and metrics
    """
    start_time = time.time()
    
    # Validate input
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")
    
    file_size_mb = os.path.getsize(pdf_path) / (1024 * 1024)
    logger.info(f"Processing PDF: {pdf_path} ({file_size_mb:.2f} MB)")
    
    pdf_name = os.path.basename(pdf_path).split(".")[0]
    if not output_dir:
        output_dir = os.path.dirname(pdf_path)
    
    # Prepare for processing
    file_name_list = [pdf_name]
    pdf_bytes_list = [read_fn(pdf_path)]
    lang_list = [lang]
    
    logger.info(f"Using backend: {backend}, language: {lang}")
    
    # Execute parsing
    parse_start = time.time()
    try:
        do_parse(
            output_dir=output_dir,
            pdf_file_names=file_name_list,
            pdf_bytes_list=pdf_bytes_list,
            p_lang_list=lang_list,
            backend=backend,
            parse_method="auto",
            formula_enable=True,
            table_enable=True,
            f_draw_layout_bbox=False,  # Disable for speed
            f_draw_span_bbox=False,    # Disable for speed
            f_dump_md=True,
            f_dump_middle_json=True,
            f_dump_model_output=True,
            f_dump_orig_pdf=False,     # Disable to save space
            f_dump_content_list=True,
            f_make_md_mode=MakeMode.MM_MD,
            start_page_id=0,
            end_page_id=None
        )
        parse_time = time.time() - parse_start
        
        output_path = os.path.join(output_dir, pdf_name)
        
        # Collect metrics
        total_time = time.time() - start_time
        
        # Count output files
        output_files = []
        if os.path.exists(output_path):
            for root, dirs, files in os.walk(output_path):
                output_files.extend(files)
        
        results = {
            "status": "success",
            "pdf_file": pdf_path,
            "file_size_mb": file_size_mb,
            "output_path": output_path,
            "backend": backend,
            "language": lang,
            "parse_time_seconds": parse_time,
            "total_time_seconds": total_time,
            "output_files_count": len(output_files),
            "processing_speed_mb_per_sec": file_size_mb / total_time if total_time > 0 else 0
        }
        
        # Log results
        logger.info(f"✅ Successfully parsed PDF to: {output_path}")
        logger.info(f"📊 Metrics:")
        logger.info(f"   - Parse time: {parse_time:.2f}s")
        logger.info(f"   - Total time: {total_time:.2f}s")
        logger.info(f"   - Speed: {results['processing_speed_mb_per_sec']:.2f} MB/s")
        logger.info(f"   - Output files: {len(output_files)}")
        
        # Print summary
        print("\n" + "="*60)
        print("📄 PDF Processing Complete!")
        print("="*60)
        print(f"✅ Status: SUCCESS")
        print(f"📁 Input: {pdf_path}")
        print(f"📂 Output: {output_path}")
        print(f"⚙️  Backend: {backend}")
        print(f"🌐 Language: {lang}")
        print(f"📏 File Size: {file_size_mb:.2f} MB")
        print(f"⏱️  Parse Time: {parse_time:.2f} seconds")
        print(f"⏱️  Total Time: {total_time:.2f} seconds")
        print(f"🚀 Speed: {results['processing_speed_mb_per_sec']:.2f} MB/sec")
        print(f"📝 Output Files: {len(output_files)}")
        print("="*60 + "\n")
        
        return results
        
    except Exception as e:
        error_time = time.time() - start_time
        logger.error(f"❌ Error processing PDF: {str(e)}")
        logger.error(f"   - Time before error: {error_time:.2f}s")
        
        results = {
            "status": "failed",
            "pdf_file": pdf_path,
            "error": str(e),
            "time_before_error": error_time
        }
        
        print("\n" + "="*60)
        print("❌ PDF Processing Failed!")
        print("="*60)
        print(f"📁 Input: {pdf_path}")
        print(f"⚠️  Error: {str(e)}")
        print(f"⏱️  Time: {error_time:.2f} seconds")
        print("="*60 + "\n")
        
        raise

if __name__ == '__main__':
    # Configuration
    input_pdf = r"E://research//BRD LifeInsurance.pdf"
    output_directory = "./mineru_output"
    
    # Backend options:
    # - "pipeline": CPU-based, slower but works everywhere (RECOMMENDED for limited GPU)
    # - "vlm-auto-engine": GPU-based, faster but needs good GPU
    # - "hybrid-auto-engine": Best accuracy but needs powerful GPU
    backend_choice = "pipeline"
    
    # Language options: en, ch, ja, korean, etc.
    language = "en"
    
    print("\n" + "="*60)
    print("🚀 MinerU PDF Processing - Production Ready")
    print("="*60)
    print(f"📄 PDF File: {input_pdf}")
    print(f"📂 Output Dir: {output_directory}")
    print(f"⚙️  Backend: {backend_choice}")
    print(f"🌐 Language: {language}")
    print("="*60 + "\n")
    
    if not os.path.exists(input_pdf):
        print(f"❌ Error: The file '{input_pdf}' was not found.")
        print(f"Please update the path in the script.")
        exit(1)
    
    try:
        # Process the PDF with performance tracking
        results = pdf_parse_example(
            pdf_path=input_pdf,
            output_dir=output_directory,
            backend=backend_choice,
            lang=language
        )
        
        # Save processing metrics
        metrics_file = os.path.join(output_directory, "processing_metrics.json")
        with open(metrics_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        print(f"📊 Metrics saved to: {metrics_file}")
        
        # Performance assessment
        parse_time = results['parse_time_seconds']
        if parse_time < 30:
            print("✅ Performance: EXCELLENT (< 30s)")
        elif parse_time < 120:
            print("✅ Performance: GOOD (< 2 min)")
        elif parse_time < 300:
            print("⚠️  Performance: ACCEPTABLE (< 5 min)")
        else:
            print("⚠️  Performance: SLOW (> 5 min) - Consider optimizations")
        
        print("\n💡 Next Steps:")
        print("   1. Check output files in:", results['output_path'])
        print("   2. Review the generated .md file for content")
        print("   3. Use _content_list.json for RAG chunking")
        print("   4. Images are in the 'images' folder")
        
    except KeyboardInterrupt:
        print("\n\n⚠️  Processing interrupted by user (Ctrl+C)")
        print("Partial results may be available in output directory")
        exit(1)
    except Exception as e:
        print(f"\n❌ Fatal Error: {str(e)}")
        logger.exception("Fatal error during PDF processing")
        exit(1)