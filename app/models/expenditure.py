from pydantic import BaseModel


class Expenditure(BaseModel):
    """
    지출 내역을 나타내는 데이터 모델입니다.
    
    Attributes:
        date: 지출 날짜
        description: 지출 설명
        category: 지출 카테고리
        amount: 지출 금액
    """
    date: str
    description: str
    category: str
    amount: float
