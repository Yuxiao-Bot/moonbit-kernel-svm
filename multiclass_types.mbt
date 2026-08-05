///|
/// Stores one binary model per sorted class for one-vs-rest prediction.
pub struct MulticlassModel {
  ordered_classes : Array[Int]
  class_models : Array[BinaryModel]
  input_columns : Int
} derive(Eq, Debug)
