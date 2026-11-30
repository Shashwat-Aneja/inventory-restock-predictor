import pytest
from restock_predictor import predict_restock

def test_safety_buffer_changes_all_planning_thresholds_consistently(tmp_path):
    source=tmp_path/'a.csv';source.write_text('day,stock_left\n1,140\n2,130\n')
    baseline=predict_restock(source,threshold=100)
    buffered=predict_restock(source,threshold=100,safety_stock=50,timeline_days=1)
    assert baseline['status']=='healthy' and buffered['status']=='restock'
    assert buffered['restock_threshold']==150 and buffered['base_restock_threshold']==100
    assert buffered['timeline'][0]['status']=='restock' and buffered['days_until_threshold']==0

@pytest.mark.parametrize('buffer',[-1,True,float('nan'),float('inf')])
def test_invalid_buffer_fails_before_input(buffer):
    assert predict_restock('missing',safety_stock=buffer) is None
