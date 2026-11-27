import ij.IJ;
import ij.ImagePlus;
import ij.ImageStack;
import ij.CompositeImage;
import ij.io.FileSaver;
import ij.process.ImageProcessor;
import ij.process.ColorProcessor;
import ij.process.LUT;
import java.awt.Color;
import java.awt.image.BufferedImage;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.util.*;
import javax.imageio.ImageIO;

/** Genuine ImageJ rendering, launched once for an entire TSV batch. */
public class FijiCompositeMaxBatch {
    static final String[] CHANNELS={"Mito","AGP","RNA","ER","DNA"};
    static final double[] LOW={1078,426,360,238,238};
    static final double[] HIGH={10191,22225,33716,14272,20508};
    static final Color[] COLORS={Color.red,null,Color.yellow,Color.green,Color.cyan};

    static void render(String[] row,LUT orange,boolean saveChannels,boolean saveTiff) throws Exception {
        if(row.length!=8)throw new IllegalArgumentException("Invalid job row");
        Path dest=Paths.get(row[1]);Files.createDirectories(dest);
        ImageStack stack=null;
        ImageProcessor[] originals=new ImageProcessor[5];
        for(int c=0;c<5;c++){
            ImagePlus raw=IJ.openImage(row[c+3]);
            if(raw==null||raw.getBitDepth()!=16||raw.getStackSize()!=1)
                throw new IllegalArgumentException("Expected single-plane 16-bit TIFF: "+row[c+3]);
            if(stack==null)stack=new ImageStack(raw.getWidth(),raw.getHeight());
            if(raw.getWidth()!=stack.getWidth()||raw.getHeight()!=stack.getHeight())
                throw new IllegalArgumentException("Channel dimensions disagree");
            originals[c]=raw.getProcessor().duplicate();
            stack.addSlice(CHANNELS[c],originals[c].duplicate());raw.close();
        }
        ImagePlus hyper=new ImagePlus(row[0],stack);hyper.setDimensions(5,1,1);
        CompositeImage composite=new CompositeImage(hyper,CompositeImage.COMPOSITE);
        for(int c=0;c<5;c++){
            LUT lut=c==1?(LUT)orange.clone():LUT.createLutFromColor(COLORS[c]);
            lut.min=LOW[c];lut.max=HIGH[c];composite.setChannelLut(lut,c+1);
        }
        composite.setActiveChannels("11111");composite.setPosition(1,1,1);
        composite.setDisplayRange(LOW[0],HIGH[0]);
        composite.setProp("CompositeProjection","Max");
        composite.setProperty("Info","CPJUMP1 display ranges: C1 Mito Red 1078-10191; C2 AGP Orange Hot 426-22225; C3 RNA Yellow 360-33716; C4 ER Green 238-14272; C5 DNA Cyan 238-20508. CompositeProjection=Max");
        composite.updateImage();
        BufferedImage merged=composite.getBufferedImage();
        int width=merged.getWidth(),height=merged.getHeight();
        int[] expected=new int[width*height];
        for(int c=0;c<5;c++){
            LUT lut=composite.getChannelLut(c+1);
            if(lut.min!=LOW[c]||lut.max!=HIGH[c])throw new IllegalStateException("Display range changed");
            ImageProcessor ip=originals[c].duplicate();ip.setLut(lut);ip.setMinAndMax(LOW[c],HIGH[c]);
            BufferedImage image=new ColorProcessor(ip.createImage()).getBufferedImage();
            if(saveChannels)ImageIO.write(image,"png",dest.resolve(CHANNELS[c]+"_color.png").toFile());
            for(int y=0;y<height;y++)for(int x=0;x<width;x++){
                int index=y*width+x,value=image.getRGB(x,y),old=expected[index];
                int red=Math.max((old>>>16)&255,(value>>>16)&255);
                int green=Math.max((old>>>8)&255,(value>>>8)&255);
                int blue=Math.max(old&255,value&255);
                expected[index]=(red<<16)|(green<<8)|blue;
            }
            if(!Arrays.equals((short[])originals[c].getPixels(),(short[])stack.getProcessor(c+1).getPixels()))
                throw new IllegalStateException("Raw pixels changed");
        }
        for(int y=0;y<height;y++)for(int x=0;x<width;x++)
            if((merged.getRGB(x,y)&0xffffff)!=expected[y*width+x])
                throw new IllegalStateException("RGB component maximum validation failed");
        if(saveTiff){
            Path tiff=dest.resolve("composite_16bit.tif");
            if(!new FileSaver(composite).saveAsTiff(tiff.toString()))throw new IllegalStateException("TIFF save failed");
            ImagePlus reopened=IJ.openImage(tiff.toString());
            if(!(reopened instanceof CompositeImage)||reopened.getBitDepth()!=16||reopened.getNChannels()!=5)
                throw new IllegalStateException("Invalid reopened composite");
            for(int c=0;c<5;c++){
                if(!Arrays.equals((short[])reopened.getStack().getProcessor(c+1).getPixels(),(short[])originals[c].getPixels()))
                    throw new IllegalStateException("Saved raw pixels changed");
                LUT lut=((CompositeImage)reopened).getChannelLut(c+1);
                if(lut.min!=LOW[c]||lut.max!=HIGH[c])throw new IllegalStateException("Saved display ranges changed");
            }
            if(!"Max".equals(reopened.getProp("CompositeProjection")))throw new IllegalStateException("Saved projection changed");
            reopened.close();
        }
        Path target=dest.resolve(row[2]);Path temporary=dest.resolve(row[2]+".rendering");
        if(!ImageIO.write(merged,"png",temporary.toFile()))throw new IllegalStateException("PNG writer unavailable");
        Files.move(temporary,target,StandardCopyOption.REPLACE_EXISTING);
        composite.close();
        String report="{\"engine\":\"ImageJ "+IJ.getVersion()+"\",\"mode\":\"Composite Max\",\"width\":"+width+",\"height\":"+height+",\"rgb_max_mismatch_pixels\":0,\"raw_pixels_unchanged\":true}";
        Files.write(dest.resolve("imagej_validation.json"),report.getBytes(StandardCharsets.UTF_8));
    }

    public static void main(String[] args) throws Exception {
        if(args.length!=4)throw new IllegalArgumentException("plan.tsv orange-hot.lut save-channels save-tiff");
        byte[] data=Files.readAllBytes(Paths.get(args[1]));
        if(data.length!=768)throw new IllegalArgumentException("Expected 768-byte LUT");
        LUT orange=new LUT(Arrays.copyOfRange(data,0,256),Arrays.copyOfRange(data,256,512),Arrays.copyOfRange(data,512,768));
        List<String> rows=Files.readAllLines(Paths.get(args[0]),StandardCharsets.UTF_8);
        int failures=0;
        for(int i=1;i<rows.size();i++){
            if(rows.get(i).trim().isEmpty())continue;
            String[] row=rows.get(i).split("\t",-1);
            try{
                render(row,orange,Boolean.parseBoolean(args[2]),Boolean.parseBoolean(args[3]));
                System.out.println("Completed "+row[0]);
            }catch(Exception error){
                failures++;System.err.println("FAILED "+row[0]+": "+error);error.printStackTrace(System.err);
            }
        }
        if(failures>0)throw new IllegalStateException(failures+" field(s) failed; see render.log");
    }
}
