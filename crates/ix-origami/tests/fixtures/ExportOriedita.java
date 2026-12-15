import java.io.File;
import oriedita.editor.databinding.ApplicationModel;
import oriedita.editor.export.CpExporter;
import oriedita.editor.export.FoldImporter;
class ExportOriedita {
  public static void main(String[] args) throws Exception {
    var model = new ApplicationModel();
    model.setCpExportWarning(true);
    var save = new FoldImporter().doImport(new File(args[0]));
    new CpExporter(null, model).doExport(save, new File(args[1]));
  }
}
