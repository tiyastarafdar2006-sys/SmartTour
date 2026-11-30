import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

# Colors
NAVY_HEADER = "1F4E78"
NAVY_SUB = "2F5597"
ICE_BLUE = "D9E1F2"
ZEBRA_FILL = "F9FAFC"
WHITE = "FFFFFF"
ALERT_FILL = "FCE4D6"
SUCCESS_FILL = "E2EFDA"
GRAY_TEXT = "595959"

font_title = Font(name="Segoe UI", size=14, bold=True, color="1F4E78")
font_subtitle = Font(name="Segoe UI", size=10, italic=True, color="595959")
font_header = Font(name="Segoe UI", size=10, bold=True, color=WHITE)
font_subhdr = Font(name="Segoe UI", size=10, bold=True, color=WHITE)
font_bold = Font(name="Segoe UI", size=10, bold=True)
font_regular = Font(name="Segoe UI", size=10)
font_small = Font(name="Segoe UI", size=9, italic=True, color="595959")

fill_header = PatternFill(start_color=NAVY_HEADER, end_color=NAVY_HEADER, fill_type="solid")
fill_subhdr = PatternFill(start_color=NAVY_SUB, end_color=NAVY_SUB, fill_type="solid")
fill_zebra = PatternFill(start_color=ZEBRA_FILL, end_color=ZEBRA_FILL, fill_type="solid")
fill_alert = PatternFill(start_color=ALERT_FILL, end_color=ALERT_FILL, fill_type="solid")
fill_success = PatternFill(start_color=SUCCESS_FILL, end_color=SUCCESS_FILL, fill_type="solid")

thin_border_side = Side(border_style="thin", color="D9D9D9")
thin_border = Border(left=thin_border_side, right=thin_border_side, top=thin_border_side, bottom=thin_border_side)
thick_bottom = Border(bottom=Side(border_style="medium", color="1F4E78"))
double_bottom = Border(top=thin_border_side, bottom=Side(border_style="double", color="1F4E78"))

def apply_sheet_formatting(ws, title, subtitle):
    ws.views.sheetView[0].showGridLines = True
    ws.merge_cells("A1:K1")
    ws["A1"] = title
    ws["A1"].font = font_title
    ws["A1"].alignment = Alignment(vertical="center")
    
    ws.merge_cells("A2:K2")
    ws["A2"] = subtitle
    ws["A2"].font = font_subtitle
    ws["A2"].alignment = Alignment(vertical="center")
    
    ws.row_dimensions[1].height = 24
    ws.row_dimensions[2].height = 18
    ws.row_dimensions[3].height = 8

def auto_fit_columns(ws, min_width=12):
    for col in ws.columns:
        col_letter = get_column_letter(col[0].column)
        max_len = 0
        for cell in col:
            # ignore merged title cells in row 1-2
            if cell.row in [1, 2]:
                continue
            if cell.value is not None:
                max_len = max(max_len, len(str(cell.value)))
        ws.column_dimensions[col_letter].width = max(max_len + 4, min_width)

print("Base openpyxl helper loaded.")
